#!/usr/bin/env bash
# Run inside the managed PostgreSQL container as its OS postgres user.
set -euo pipefail

psql -Xqw -U postgres -d reactions_production_db -v ON_ERROR_STOP=1 <<'SQL'
\getenv reader_password RETRO_DB_PASSWORD
BEGIN;
-- Serialize initialization when multiple benchmark runs start together.
SELECT pg_advisory_xact_lock(703143) \gset
SET LOCAL password_encryption TO 'scram-sha-256';
SELECT format('CREATE ROLE retro_reader LOGIN PASSWORD %L', :'reader_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'retro_reader')
\gexec
ALTER ROLE retro_reader NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS NOINHERIT;
ALTER ROLE retro_reader SET default_transaction_read_only TO on;
REVOKE ALL ON DATABASE reactions_production_db FROM PUBLIC, retro_reader;
GRANT CONNECT ON DATABASE reactions_production_db TO retro_reader;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM retro_reader;
GRANT USAGE ON SCHEMA public TO retro_reader;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC, retro_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO retro_reader;
COMMIT;
SQL

hba=$(psql -XAtw -U postgres -d postgres -c 'SHOW hba_file')
new_hba=$(mktemp "$hba.XXXXXX")
trap 'rm -f -- "$new_hba"' EXIT
cat > "$new_hba" <<'HBA'
local all                     postgres                                  peer
local all                     all                                       reject
host  reactions_production_db retro_reader all                          scram-sha-256
host  all                     all          all                          reject
HBA
if ! cmp -s "$new_hba" "$hba"; then
    mv -f -- "$new_hba" "$hba"
fi
psql -Xqw -U postgres -d postgres -v ON_ERROR_STOP=1 <<'SQL'
DO $hba$
BEGIN
    IF EXISTS (SELECT FROM pg_hba_file_rules WHERE error IS NOT NULL) THEN
        RAISE EXCEPTION 'Invalid catalog authentication configuration';
    END IF;
    IF NOT pg_reload_conf() THEN
        RAISE EXCEPTION 'Failed to reload catalog authentication configuration';
    END IF;
END
$hba$;
SQL
for attempt in {1..10}; do
    # Verify that even the bootstrap account's own password cannot authorize a TCP login.
    if ! PGPASSWORD="$POSTGRES_PASSWORD" psql -Xqw -h 127.0.0.1 -U postgres \
        -d reactions_production_db -c 'SELECT 1' >/dev/null 2>&1; then
        exit 0
    fi
    sleep 1
done
echo "The catalog still accepts the administrator over TCP." >&2
exit 1
