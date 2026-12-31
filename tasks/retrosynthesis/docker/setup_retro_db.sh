#!/usr/bin/env bash
# Start the published catalog once per Docker host and wait for its seed restore.
set -euo pipefail

docker_bin=${1:-docker}
network=${2:-corral-retro}
container=${RETRO_DB_CONTAINER:-corral-retro-db}
image=ghcr.io/lamalab-org/corral-retro-db:v3@sha256:41c53f20cb32d52941a38df4f192e9a2e8a431dea0799c2a9b3dbe65f462349f
volume=${container}-v3
host_port=${RETRO_DB_PORT:-5432}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export RETRO_DB_PASSWORD=${RETRO_DB_PASSWORD:-corral-retro-reader}

if ! "$docker_bin" network inspect "$network" >/dev/null 2>&1; then
    # Another benchmark may create the shared network between inspect and create.
    "$docker_bin" network create --driver bridge "$network" >/dev/null ||
        "$docker_bin" network inspect "$network" >/dev/null
fi

if ! "$docker_bin" image inspect "$image" >/dev/null 2>&1; then
    if [[ -n ${GITHUB_TOKEN:-} && -n ${GITHUB_USER:-} ]]; then
        printf '%s\n' "$GITHUB_TOKEN" | "$docker_bin" login ghcr.io -u "$GITHUB_USER" --password-stdin
    fi
    "$docker_bin" pull "$image"
fi

if ! "$docker_bin" container inspect "$container" >/dev/null 2>&1; then
    # PostgreSQL requires a bootstrap password. Keep it separate from benchmark credentials.
    catalog_admin_password=$(od -An -v -tx1 -N32 /dev/urandom | tr -d '[:space:]')
    POSTGRES_PASSWORD=$catalog_admin_password "$docker_bin" create \
        --name "$container" --network "$network" \
        --network-alias corral-retro-db -p "127.0.0.1:${host_port}:5432" \
        -e POSTGRES_PASSWORD -e POSTGRES_HOST_AUTH_METHOD=scram-sha-256 \
        -v "$volume:/var/lib/postgresql/data" "$image" >/dev/null ||
        "$docker_bin" container inspect "$container" >/dev/null
    unset catalog_admin_password
fi

expected_image=$("$docker_bin" image inspect --format '{{.Id}}' "$image")
actual_image=$("$docker_bin" container inspect --format '{{.Image}}' "$container")
actual_volume=$("$docker_bin" container inspect --format \
    '{{range .Mounts}}{{if eq .Destination "/var/lib/postgresql/data"}}{{.Name}}{{end}}{{end}}' "$container")
if [[ $actual_image != "$expected_image" || $actual_volume != "$volume" ]]; then
    echo "Container $container requires the pinned v3 image and volume $volume." >&2
    echo "Stop and rename the existing container to keep it as a backup, then rerun the launcher." >&2
    exit 1
fi

"$docker_bin" start "$container" >/dev/null
networks() {
    "$docker_bin" inspect --format '{{range $name, $_ := .NetworkSettings.Networks}}{{println $name}}{{end}}' "$container"
}
if ! networks | grep -Fxq -- "$network"; then
    "$docker_bin" network connect --alias corral-retro-db "$network" "$container" ||
        networks | grep -Fxq -- "$network"
fi

if ! "$docker_bin" port "$container" 5432/tcp | grep -Eq ":${host_port}$"; then
    echo "The existing $container does not publish port $host_port for the host scorer. Check RETRO_DB_PORT." >&2
    exit 1
fi

# During the initial SQL restore the image accepts Unix socket connections only.
echo "Waiting for $container to finish restoring the catalog. See: docker logs -f $container" >&2
deadline=$((SECONDS + 1800))
until "$docker_bin" exec "$container" pg_isready -q -h 127.0.0.1 -p 5432; do
    if [[ $SECONDS -ge $deadline || $("$docker_bin" inspect --format '{{.State.Running}}' "$container") != true ]]; then
        echo "Database startup failed or timed out. Check: docker logs $container" >&2
        exit 1
    fi
    sleep 2
done

"$docker_bin" exec -i --user postgres -e RETRO_DB_PASSWORD "$container" bash -se \
    < "$script_dir/configure_catalog_reader.sh"

export PGPASSWORD=$RETRO_DB_PASSWORD
ready=$("$docker_bin" exec -e PGPASSWORD "$container" psql -XAtw -v ON_ERROR_STOP=1 \
    -h 127.0.0.1 -U retro_reader -d reactions_production_db \
    -c "SELECT current_setting('transaction_read_only') = 'on'
               AND NOT has_schema_privilege('public', 'CREATE')
               AND NOT has_database_privilege(current_database(), 'CREATE,TEMPORARY')
               AND NOT EXISTS (
                   SELECT FROM pg_tables
                   WHERE schemaname = 'public'
                     AND (
                         has_table_privilege(format('%I.%I', schemaname, tablename),
                                             'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER,MAINTAIN')
                         OR has_any_column_privilege(format('%I.%I', schemaname, tablename),
                                                     'INSERT,UPDATE,REFERENCES')
                     )
               )
               AND EXISTS (SELECT FROM pg_extension WHERE extname = 'rdkit')
               AND (SELECT count(*) FROM public.reactions) = 476091
               AND NOT EXISTS (
                   SELECT FROM public.reactions
                   WHERE derive_version IS NULL OR derive_version NOT IN ('v2', 'custom_v2')
               )")
if [[ $ready != t ]]; then
    echo "The catalog must match the v3 seed and support read-only access." >&2
    exit 1
fi
"$docker_bin" exec -e PGPASSWORD "$container" psql -Xqw -v ON_ERROR_STOP=1 \
    -h 127.0.0.1 -U retro_reader -d reactions_production_db -f /seed/verify_catalog.sql
echo "Catalog v3 ready for retro_reader at corral-retro-db:5432 on $network (host port $host_port)."
