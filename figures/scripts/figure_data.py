"""Pinned inputs for the Corral figures. Read only the requested Parquet columns."""

from __future__ import annotations

import hashlib
from collections import Counter
from functools import cache
from pathlib import Path

from huggingface_hub import hf_hub_download
from pyarrow import parquet

MINI = "corral-mini-annotations"
EPI = "corral-epistemic-agent-annotations"
INTERVENTION = "corral-hypothesis-falsification-annotations"
REPORTS = "corral-mini-v2"
FULL_REPORTS = "corral-full-envs-reports"
TASKS = "corral-environment-tasks"
SIMULATIONS = "corral-hypothesis-falsification-simulations"
HUMAN = "corral-human-annotations"
ANNOTATION_BIAS = "corral-annotation-bias"
VERBOSITY = "corral_runs_reports"
# To match the preprint, use the seven-environment snapshot plus only
# the wet-lab reports from the later revision cited in the paper.
WETLAB_REVISION = "a897bde85238ece4f888b3b80a5c447f704ff70b"
PUBLICATIONS = "rise_ai_scientists"
REVISIONS = {
    MINI: "babf72b626b8419af0bbf9c98e435bb2827675a5",
    EPI: "0be4dd9f17dc5fb548078ff9cfc82b169544c8c7",
    INTERVENTION: "dd9ca12c947c07161e5123a4f3bda26058d28f03",
    FULL_REPORTS: "5641fdabb28367b5c5461da36d4425bf1a57889b",
    REPORTS: "0fe9d51384582440b3ec02985af54af1f9a60645",
    TASKS: "2ec19167d9fea47cb7a10495c1c6c099522b8f55",
    SIMULATIONS: "ba9cf890a31e6028a2b4a6f1cd89c6d70d61e9af",
    HUMAN: "1e3e47746883eaabfd65af4b8eae3d839073446c",
    ANNOTATION_BIAS: "397909628bd3bb8733c75e73ff093ebd0e03830d",
    VERBOSITY: "da75a60a70c1d9797f322a20ecedc61f49b7aa0c",
    PUBLICATIONS: "c3f4234e124b41795a7fad01a6219c1e813a443a",
}
KEY = ("environment", "level", "task_id", "model", "agent", "trial")
SCIENCE = ("ai-scientist", "denario")


def provenance(*names):
    return {"jablonkagroup/" + name: REVISIONS[name] for name in names}


@cache
def fetch(name, path):
    revision = REVISIONS[name]
    if name == VERBOSITY and path.partition("/")[0].endswith("-wetlab"):
        revision = WETLAB_REVISION
    return Path(
        hf_hub_download(
            repo_id="jablonkagroup/" + name,
            repo_type="dataset",
            filename=path,
            revision=revision,
            token=False,
        )
    )


@cache
def checksums(name):
    if name == PUBLICATIONS:
        # This release has no SHA256SUMS. Pin the annual table itself.
        return {
            "yearly_counts/train-00000-of-00001.parquet": "35e94e8ca316fad993738387bdbbc2748191c4e4ae674daf0db8ab871bfb4030"
        }
    if name == VERBOSITY:
        # The older releases have LFS hashes but no published checksum file.
        manifest = Path(__file__).resolve().parents[1] / "tool-verbosity/SHA256SUMS"
    else:
        manifest = fetch(name, "SHA256SUMS")
    return {
        filename: digest
        for digest, filename in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }


@cache
def verified(name, filename):
    digest = checksums(name)[filename]
    path = fetch(name, filename)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Bad checksum for {name}/{filename}")
    return path


def shard(name, config):
    return verified(name, f"{config}/train-00000-of-00001.parquet")


@cache
def mini_tasks():
    """Key the 54 task definitions by the same identifiers as the released trials."""
    data = parquet.ParquetFile(shard(TASKS, "v2/mini-v2"))
    tasks = {}
    for r in data.read(
        columns=["environment", "level", "task_id", "in_mini_v2", "full_json"]
    ).to_pylist():
        key = r["environment"], str(r["level"]), r["task_id"]
        if not r["in_mini_v2"] or key in tasks:
            raise ValueError(f"Invalid Mini task {key}")
        tasks[key] = r["full_json"]
    if len(tasks) != 54 or set(Counter(k[0] for k in tasks).values()) != {6}:
        raise ValueError("Expected six tasks for each of nine Mini environments")
    return tasks


@cache
def files(name):
    """Use the release's exact shard list, even when working offline."""
    result = [
        verified(name, filename)
        for filename in checksums(name)
        if filename.startswith("data/train-") and filename.endswith(".parquet")
    ]
    if len(result) != (1 if name == INTERVENTION else 9):
        raise ValueError(f"Unexpected shards for {name}")
    return result


def slot(row):
    return tuple(str(row[k]) for k in KEY)


def table(name, *columns):
    """Stream graph text only when needed. Never convert absent annotations to zeros."""
    seen, ids = set(), set()
    for path in files(name):
        pf = parquet.ParquetFile(path)
        fields = [*KEY, "source_trial_id"]
        if name != INTERVENTION:
            fields += [
                "trace_id",
                *(
                    k
                    for k in pf.schema_arrow.names
                    if k.startswith(("pattern_", "check_"))
                ),
            ]
        if name == EPI:
            fields += [
                "annotation_available",
                "content_filter",
                "content_filter_before_first_turn",
                "score",
                "success",
            ]
        fields = list(dict.fromkeys([*fields, *columns]))
        if missing := set(fields) - set(pf.schema_arrow.names):
            raise ValueError(f"Missing columns in {name}: {missing}")
        for batch in pf.iter_batches(batch_size=16, columns=fields):
            for row in batch.to_pylist():
                key = slot(row)
                eid = row["source_trial_id"]
                if key in seen or not eid or eid in ids or row["trial"] not in range(5):
                    raise ValueError(f"Invalid or duplicate trial {key} in {name}")
                seen.add(key)
                ids.add(eid)
                row["level"] = str(row["level"])
                yield row
    if len(seen) != {MINI: 5400, EPI: 1620, INTERVENTION: 300}[name]:
        raise ValueError(f"Incomplete release {name}")
    counts = Counter(key[:-1] for key in seen)
    if set(counts.values()) != {5}:
        raise ValueError(f"Missing trial slots in {name}")


@cache
def report_files(config, part=None):
    """Fetch only the configuration a figure needs, using the release checksums."""
    paths = []
    for name in checksums(REPORTS):
        if not name.startswith(config + "/train-") or not name.endswith(".parquet"):
            continue
        if part is not None and not name.startswith(f"{config}/train-{part}"):
            continue
        paths.append(verified(REPORTS, name))
    if not paths:
        raise ValueError(f"No report files for {config}/{part}")
    return paths


def report_rows(config, *columns, part=None):
    for path in report_files(config, part):
        for batch in parquet.ParquetFile(path).iter_batches(
            batch_size=4 if config == "traces" else 128, columns=columns or None
        ):
            yield from batch.to_pylist()


@cache
def outcomes():
    cols = [
        "study",
        "execution_id",
        "trace_id",
        *KEY,
        "score",
        "success",
        "error",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "provider_refusal",
        "content_filter",
        "annotation_available",
    ]
    result = {}
    for row in report_rows("trials", *cols):
        key = row["execution_id"]
        if key in result:
            raise ValueError(f"Duplicate execution {key}")
        result[key] = row
    if Counter(r["study"] for r in result.values()) != {
        "mini": 5400,
        "epistemic": 1620,
        "intervention": 300,
    }:
        raise ValueError("Unexpected Mini v2 trial coverage")
    return result


def joined(name):
    study = {MINI: "mini", EPI: "epistemic"}[name]
    for row in table(name):
        eid = row["source_trial_id"]
        src = outcomes()[eid]
        if (
            src["study"] != study
            or slot(row) != slot(src)
            or row["trace_id"] != src["trace_id"]
        ):
            raise ValueError(f"Mismatched execution {eid}")
        for key in (
            "success",
            "score",
            "content_filter",
            "annotation_available",
            "provider_refusal",
            "input_tokens",
            "output_tokens",
            "estimated_cost_usd",
        ):
            if key in row and row[key] != src[key]:
                raise ValueError(f"Report and annotation disagree on {key} for {eid}")
            row[key] = src[key]
        row["error"] = src["error"] or ""
        yield row


@cache
def mini_trials():
    return list(joined(MINI))


@cache
def epistemic_trials():
    rows = list(joined(EPI))
    for row in rows:
        if not row["annotation_available"] and not (
            row["content_filter_before_first_turn"]
            and not row["success"]
            and row["score"] == 0
        ):
            raise ValueError(f"Unexplained missing annotation {slot(row)}")
    if sum(r["annotation_available"] for r in rows) != 1604:
        raise ValueError("Unexpected Epistemic coverage")
    return rows


@cache
def evidence():
    """All replay attempts, including trials that did not produce an answer."""
    records = parquet.ParquetFile(shard(SIMULATIONS, "data/trials")).read().to_pylist()
    expected = {
        eid
        for eid, r in outcomes().items()
        if r["study"] in {"mini", "epistemic"}
        and r["environment"] in {"wetlab", "spectra_elucidation"}
    }
    if len(records) != 1560 or len(expected) != len(records):
        raise ValueError("Unexpected replay coverage")
    for record in records:
        eid = record["execution_id"]
        expected.remove(eid)
        row = outcomes()[eid]
        if (
            slot(row) != slot(record)
            or row["study"] != record["study"]
            or row["success"] != record["success"]
        ):
            raise ValueError(f"Replay differs from trial {eid}")
    return records
