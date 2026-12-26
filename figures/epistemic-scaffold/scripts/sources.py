"""Read the pinned HF releases and the GitHub trial counts for the scaffold figure."""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from pyarrow import parquet

HERE = Path(__file__).resolve().parents[1]  # figures/epistemic-scaffold
DATA_DIR = HERE / "data"
REFERENCE = HERE.parent / "epistemic-annotation/five-panel-source-data"
sys.path.append(str(REFERENCE))
from aggregate import GROUPS  # noqa: E402
from aggregate import MODELS as ALL_MODELS  # noqa: E402

MODELS = {
    key: f"{family}{'-' if family == 'GPT' else ' '}{version}"
    for family, version, key, _ in ALL_MODELS
    if family in {"Claude Opus", "GPT"}
}
NATIVE = {key: agent for _, _, key, agent in ALL_MODELS if key in MODELS}
AGENTS = ("react", "native", "epistemic")
ERRORS = (
    "insufficient_validation",
    "known_invalid_submission",
    "validation_submission_mismatch",
)
TRIAL_COLUMNS = [
    "trace_id",
    "environment",
    "level",
    "task_id",
    "agent",
    "model",
    "trial",
    *("pattern_" + name for name in GROUPS["Graph breakdowns"]),
    *("check_" + name for name in GROUPS["Per-trace checks"]),
]
CACHE = HERE.parents[1] / ".corral/epistemic-scaffold"
MINI = (
    "MrtinoRG/corral-annotations",
    "4b1b5240ddc8d09e7cb0fc28659067126583abb7",
    "corral-mini/20261219-reviewed-v2/manifest.json",
    "57b0609c3f64198b59bc8b50abaaadde9f3f6fcb59645a7cad1942170a6974e8",
)
EPI = (
    "MrtinoRG/corral-epistemic-annotations",
    "3107e9fa8d0b49f33e202486344c9c86d7a4b4c4",
    "manifest.json",
    "026d31a73ede127f905127e67d150bd56420b7efc05c567688d14652eef102f1",
)
# The reviewed traces in panels d through f and the appendix predate the Claude reruns.
TRIALS = "a7c91fcd08b1ba74dcf559cc105d6521f064fade"
SCORES_SHA = "f0340e701dc1e33c96aecf66b3e8b8cba6c01aa93924931c0e7c3136ac9f2e8a"
# Panel c includes the 90 Claude Spectra reruns on origin/epistemic_agent_runs.
PERFORMANCE_TRIALS = "1c04e31458c05745f21b4b1310a331a3c0fabcc3"
PERFORMANCE_SCORES_SHA = (
    "adc8b456b658052c4f884cad0553877f84bcac4912adab5c66116609c979a477"
)
ENVIRONMENTS = (
    "corral_md",
    "inference_opt",
    "psychometrics",
    "resistor_network",
    "retrosynthesis",
    "spectra_elucidation",
    "stargazer",
    "wetlab",
)
REFUSAL = re.compile(r"content_filter|usage policy|\brefusal\b", re.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hf_file(release, name, sha=None):
    repo, rev, *_ = release
    args = {"repo_id": repo, "revision": rev, "filename": name, "repo_type": "dataset"}
    try:
        path = hf_hub_download(**args, local_files_only=True)
    except LocalEntryNotFoundError:
        path = hf_hub_download(**args)
    path = Path(path)
    if sha is not None and digest(path.read_bytes()) != sha:
        raise ValueError(f"Checksum mismatch for {repo}/{name}")
    return path


def manifest(release):
    name, sha = release[2:]
    return json.loads(hf_file(release, name, sha).read_bytes())


def table(release, config, columns=None):
    path = hf_file(release, config["path"], config["sha256"])
    f = parquet.ParquetFile(path)
    if f.metadata.num_rows != config["rows"]:
        raise ValueError(f"Unexpected row count for {path}")
    for batch in f.iter_batches(batch_size=32, columns=columns):
        yield from batch.to_pylist()


def matched_traces():
    """Yield matched indicator and graph records for the scaffold comparison."""
    yield from matched_baselines()
    info = manifest(EPI)
    sample = info["panel_d"]
    omit = set(sample["exclude_trace_ids"])
    seen = set()
    columns = [*TRIAL_COLUMNS, "in_matched_sample", "nodes_json", "edges_json"]
    for row in table(EPI, info["configs"]["default"], columns):
        tid = row["trace_id"]
        if tid in seen or row["in_matched_sample"] != (tid not in omit):
            raise ValueError(f"Invalid matched sample entry for {tid}")
        seen.add(tid)
        if row["in_matched_sample"]:
            # The single Epistemic record serves as both indicator and graph.
            yield row, row
    if not omit <= seen or len(seen - omit) != sample["matched_trials"]:
        raise ValueError(f"Unmatched trials in {EPI[0]}")


def matched_baselines():
    """Join Mini's separately stored indicators and reviewed graphs."""
    identity = ["input_fingerprint", "source_graph_sha256"]
    columns = ["trace_id", *identity, "nodes_json", "edges_json"]
    info = manifest(MINI)
    sample = info["panel_d"]
    omit = set(sample["exclude_trace_ids"])
    seen = set()
    for name in sample["indicator_configs"]:
        # Index the small table and stream the larger graphs in batches.
        pending = {}
        for row in table(MINI, info["configs"][name], [*TRIAL_COLUMNS, *identity]):
            tid = row["trace_id"]
            if tid in seen:
                raise ValueError(f"Duplicate trace {tid}")
            seen.add(tid)
            pending[tid] = row
        graphs = name.removesuffix("_indicators") + "_annotations"
        for graph in table(MINI, info["configs"][graphs], columns):
            tid = graph["trace_id"]
            row = pending.pop(tid, None)
            if row is None or any(row[k] != graph[k] for k in identity):
                raise ValueError(f"Unmatched graph {tid} in {graphs}")
            if tid not in omit:
                yield row, graph
        if pending:
            raise ValueError(f"Missing {len(pending)} graphs in {graphs}")
    if not omit <= seen or len(seen - omit) != sample["matched_trials"]:
        raise ValueError(f"Unmatched trials in {MINI[0]}")


@cache
def github_client():
    token = subprocess.check_output(
        ["gh", "auth", "token", "--hostname", "github.com"], text=True
    ).strip()
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.raw+json",
        }
    )
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
    return session


def github(revision, path):
    response = github_client().get(
        f"https://api.github.com/repos/lamalab-org/corral/contents/reports/{path}",
        params={"ref": revision},
        timeout=180,
    )
    response.raise_for_status()
    return response.content


def pinned_report(path, revision=TRIALS):
    """Read indexes and run reports from the same commit, even in a newer checkout."""
    local = subprocess.run(
        ["git", "show", f"{revision}:reports/{path}"],
        check=False,
        cwd=HERE,
        capture_output=True,
    )
    return local.stdout if local.returncode == 0 else github(revision, path)


def trial_index(env, revision=TRIALS):
    """Read the pinned trial-level outcomes, including the Opus-only scaffolds."""
    data = pinned_report(f"{env}/mini-v2/trials.csv", revision)
    return csv.DictReader(io.StringIO(data.decode(), newline=""))


def trial_counts(revision=TRIALS):
    """Reduce the pinned trial indexes to counts, keeping refusal flags separate."""
    trials = defaultdict(lambda: defaultdict(list))
    for env in ENVIRONMENTS:
        for r in trial_index(env, revision):
            model, agent = r["model"], r["agent"]
            if model not in MODELS:
                continue
            if agent == NATIVE[model]:
                agent = "native"
            if agent in AGENTS:
                trials[model, env, r["level"], r["task_id"]][agent].append(r)

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        ["model", "environment", "level", "task_id"]
        + [f"{a}_{k}" for a in AGENTS for k in ("passes", "refusals")]
    )
    for key, groups in sorted(trials.items()):
        row = list(key)
        for arm in AGENTS:
            runs = groups.get(arm, [])
            if not runs:
                row.extend(["", ""])
                continue
            if sorted(int(r["trial"]) for r in runs) != list(range(5)):
                raise ValueError(f"Expected five distinct trials for {key}, {arm}")
            row += [
                sum(r["success"] == "True" for r in runs),
                sum(bool(REFUSAL.search(r["error"])) for r in runs),
            ]
        writer.writerow(row)
    return buffer.getvalue().encode()


def task_scores(*, performance=False):
    revision, expected = (
        (PERFORMANCE_TRIALS, PERFORMANCE_SCORES_SHA)
        if performance
        else (TRIALS, SCORES_SHA)
    )
    path = CACHE / revision / "task-scores.csv"
    data = path.read_bytes() if path.exists() else b""
    if digest(data) != expected:
        data = trial_counts(revision)
        if digest(data) != expected:
            raise ValueError("Unexpected GitHub trial counts")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return list(csv.DictReader(io.StringIO(data.decode())))
