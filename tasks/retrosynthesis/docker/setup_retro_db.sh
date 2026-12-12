#!/usr/bin/env bash
# Start the published catalog once per Docker host and wait for its seed restore.
set -euo pipefail

docker_bin=${1:-docker}
network=${2:-corral-retro}
container=${RETRO_DB_CONTAINER:-corral-retro-db}
image=ghcr.io/lamalab-org/corral-retro-db:v2
host_port=${RETRO_DB_PORT:-5432}
# An explicit RETRO_DB_PASSWORD is also used by the benchmark's host-side scorer.
export POSTGRES_PASSWORD=${RETRO_DB_PASSWORD:-${POSTGRES_PASSWORD:-postgres}}

if ! "$docker_bin" network inspect "$network" >/dev/null 2>&1; then
    # Another benchmark may create the shared network between inspect and create.
    "$docker_bin" network create --driver bridge "$network" >/dev/null ||
        "$docker_bin" network inspect "$network" >/dev/null
fi

if ! "$docker_bin" container inspect "$container" >/dev/null 2>&1; then
    if ! "$docker_bin" image inspect "$image" >/dev/null 2>&1; then
        if [[ -n ${GITHUB_TOKEN:-} && -n ${GITHUB_USER:-} ]]; then
            echo "$GITHUB_TOKEN" | "$docker_bin" login ghcr.io -u "$GITHUB_USER" --password-stdin
        fi
        "$docker_bin" pull "$image"
    fi
    "$docker_bin" create --name "$container" --network "$network" \
        --network-alias corral-retro-db -p "127.0.0.1:${host_port}:5432" \
        -e POSTGRES_PASSWORD -v "${container}-v2:/var/lib/postgresql/data" "$image" >/dev/null ||
        "$docker_bin" container inspect "$container" >/dev/null
fi

if [[ $("$docker_bin" inspect --format '{{.Config.Image}}' "$container") != "$image" ]]; then
    echo "Container $container already exists with a different image. Expected $image." >&2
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

export PGPASSWORD=$POSTGRES_PASSWORD
ready=$("$docker_bin" exec -e PGPASSWORD "$container" psql -XAtw -v ON_ERROR_STOP=1 \
    -h 127.0.0.1 -U "${RETRO_DB_USER:-postgres}" -d "${RETRO_DB_NAME:-reactions_production_db}" \
    -c "SELECT 1 FROM public.reactions WHERE EXISTS (SELECT FROM pg_extension WHERE extname='rdkit') LIMIT 1")
if [[ $ready != 1 ]]; then
    echo "The restored catalog must contain reactions and the RDKit extension." >&2
    exit 1
fi
echo "Catalog ready at corral-retro-db:5432 on Docker network $network (host port $host_port)."
