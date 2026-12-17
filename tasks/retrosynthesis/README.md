# Retrosynthesis Task Environment

This directory contains the retrosynthesis task environment for Corral. It provides synthesis-planning benchmarks where agents query a reaction-template database, inspect candidate transformations, and submit precursor proposals for target molecules.

## Route validation

Level 2 accepts any catalog template that reproduces the prescribed step.
Each reaction must supply a positive integer `template_id`. The scorer applies
that template to the parent molecule and checks the complete precursor set
using the same catalog validation as `verify_route`. The ID can differ from
the reference ID.

The submitted molecular tree must still match the full reference tree,
including intermediate structures, stereochemistry and repeated molecules.
Atom-map numbering, equivalent SMILES and the order of sibling precursors do
not affect the score. The model receives the chemistry prompt and submission
format. This scoring rule is versioned as `retrosynthesis-prescribed-route-v4`.

Level 3 accepts catalog routes to the requested product within the step limit
and price budget. It requires at least one reaction. Level 3 and `verify_route`
check each submitted reaction against the catalog and compare precursor
connectivity, including multiplicity. `verify_step` uses the same comparison and
also accepts custom SMARTS for exploring transformations.

See the [Retro Mini v2 reports](../../reports/retrosynthesis/mini-v2/README.md)
for the rescored Level 2 results.

## Database Setup

The retrosynthesis environment uses two local, frozen databases:

- PostgreSQL with RDKit extensions for reaction templates.
- `retrosynthesis/data/buyables.sqlite` for commercial availability and prices.

Pricing lookups do not call supplier APIs or require API keys. The price of a
molecule is the frozen estimated cost in USD for 1 g, and a route's cost is the
sum of those prices for its leaf molecules.

### Docker benchmarks

From `tasks/retrosynthesis`, run the retro launcher with the usual benchmark
options. It defaults to level 2. To select level 3, add `--env-kwargs '{"level": 3}'`.

```bash
uv run python -m retrosynthesis.bench --agent react
```

The launcher pins `ghcr.io/lamalab-org/corral-retro-db:v3` by digest and
verifies the restored catalog before starting benchmark trials. Trials share
the `corral-retro` network and the `corral-retro-db` database container.
Subsequent runs reuse the v3 data volume. To upgrade an older managed
container, stop and rename it before launching v3. This keeps the old
container and its volume available for rollback.

| Caller | PostgreSQL address | Database |
| --- | --- | --- |
| Agent terminal or tool inside a retro trial | `corral-retro-db:5432` | `reactions_production_db` |
| Scorer or client on the runner host | `127.0.0.1:5432` | `reactions_production_db` |

The Retro worker image includes `psql`. The managed launcher provides a
read-only PostgreSQL service named `retro`. Both level prompts show how to
query the catalog from the agent's native shell or the Corral terminal.
In guarded Docker trials, Denario's Python code blocks also receive the
profile. Each executor gets its own private files outside the workspace.

```sh
psql -X -w "service=retro" -c 'SELECT current_user;'
```

This prints `retro_reader`. The `-X` option skips startup scripts and `-w`
prevents an interactive password prompt. Python uses the same service.

```python
import psycopg2

conn = psycopg2.connect("service=retro")
```

Both clients read the `[retro]` section of `.pg_service.conf` at
`$PGSERVICEFILE`. Its `passfile` setting points to a separate `.pgpass`
scoped to the catalog address, database and `retro_reader` role. Neither
command requires a password argument. Both files have mode `0600`.
Guarded workers get fresh files in private temporary storage outside the
saved workspace. Trials with guardrails off use the trial process's temporary
storage. The worker can read the credential. Keep the password file out of
logs and submissions.

Rebuild worker images after updating the launcher and runtime. The managed
launcher forwards `RETRO_DB_SERVICE=retro` to enable this profile. External
catalogs and local runs keep their own connection settings.

The runner publishes the host port on loopback. Set `RETRO_DB_PORT` before
the first launch to use a different host port. Trials still use port 5432.
Managed trials and the scorer connect over TCP as `retro_reader`, which has
read access to the catalog. Set `RETRO_DB_PASSWORD` before first startup to
configure that role's password. Administrative connections use the Unix
socket inside the database container as its OS `postgres` user.
For a private GHCR package, authenticate Docker on the runner with a token
that has `read:packages` access.
To use an externally managed database, pass its network with `--sandbox-network`
and forward its connection settings with `--sandbox-env`. When using the shared
`corral bench --environment retrosynthesis` command directly, start the catalog
separately and pass the level, network, and connection settings explicitly.

For host-only development, the same service can be started manually:

```bash
bash tasks/retrosynthesis/docker/setup_retro_db.sh
export RETRO_DB_USER=retro_reader
export RETRO_DB_PASSWORD=${RETRO_DB_PASSWORD:-corral-retro-reader}
```

First-start restore progress is available through `docker logs -f corral-retro-db`.

Tasks 9 and 10 need the final three entries in the existing
`database_config/add_custom_reactions.py` list (Boc removal, quinazolinone
formation, and sulfone olefination). The published `v1` image predates these
entries. After restoration, with the Python environment installed and
`RETRO_DB_*` configured, import them from `tasks/retrosynthesis`:

```bash
PYTHONPATH=database_config python -c \
  'from add_custom_reactions import CUSTOM_REACTIONS, add_reactions_from_list; add_reactions_from_list(CUSTOM_REACTIONS[-3:])'
```

They have IDs 1914400–1914402 in the updated benchmark database. The importer
compares exact SMARTS when fingerprint hashes collide, preserving the older
Boc-removal template. Task data and level 2 hints are defined directly in the
existing level 2 and level 3 generators.

## Setup

Create and activate the virtual environment from this directory:

```bash
cd tasks/retrosynthesis
uv venv --python 3.11.0
source .venv/bin/activate
uv sync
```

The bundled buyables snapshot combines CoPriNet and ChemCost records with 20
repository-authored SMILES/price rows embedded directly by the database builder
for reference-route leaves those sources do not cover. The manual values are
frozen benchmark estimates, not live vendor quotes. SMILES are canonicalized
with RDKit while retaining stereochemistry and multicomponent structures.
Duplicate records are merged by taking the minimum USD/g price; the median,
observation count, and source names remain in the database for auditing.
Snapshot details and SHA256 hashes are recorded in
`retrosynthesis/data/buyables.metadata.json`.

To rebuild the snapshot from local source files:

```bash
uv run python scripts/build_buyables.py \
  --coprinet data/raw/test_set_PC.csv \
  --chemcost data/raw/chemcost.jsonl \
  --output retrosynthesis/data/buyables.sqlite
```

The 20 built-in manual rows are added automatically on every rebuild; no
separate task-price file or option is required.

An ASKCOS `buyables.json` or `buyables.json.gz` snapshot can optionally be
included with `--askcos`. To use a database outside the package, set
`RETRO_PRICE_DB_PATH=/absolute/path/to/buyables.sqlite`.

The level-3 price budgets for tasks 1–4, 9, and 10 are the reference-route total plus 10%,
rounded up to the nearest cent. Tests enforce both complete reference-leaf
coverage and this margin.

If you prefer not to activate the environment, use `uv run` to prefix the commands below.

## Inspect The Environment Definitions

Levels 2 and 3 each have ten full-route tasks. The two longest additions have
16 and 11 reaction nodes; level 2 includes descriptions for every reaction.
Task 9 uses [TREM2 Example 2](https://patents.google.com/patent/AU2023303060A1/en),
with the two N-debenzylations represented separately. Task 10 uses
[quinazoline Example 133](https://patents.google.com/patent/WO2026086892A1/en),
with aniline substitution and acetate hydrolysis represented separately.
These are reference-route counts, not proven minimum synthesis lengths.

Build and list the retrosynthesis environment definitions from this directory:

```bash
cd tasks/retrosynthesis
source .venv/bin/activate
python -m retrosynthesis.env --level 2
```

Use `--level 3` for the budget-constrained tasks.

## Notes

- Before constructing definitions, the command validates database connectivity and schema. It fails early if the production database is unavailable or incomplete.
- Database credentials default to local PostgreSQL values, but can be overridden with `RETRO_DB_HOST`, `RETRO_DB_PORT`, `RETRO_DB_NAME`, `RETRO_DB_USER`, and `RETRO_DB_PASSWORD`.
- Pricing and availability use the bundled SQLite snapshot and never contact supplier services at runtime.
