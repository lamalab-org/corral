"""Fetch the revised graph index and behavioral check columns at a pinned revision."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

rev = "cdcde80e2f10fb89f9766eaceddd27d9f1da67f8"
repo = "MrtinoRG/corral-annotations"
cache = Path.home() / ".cache/corral-mini-epistemic" / rev
cache.mkdir(parents=True, exist_ok=True)


def fetch(path):
    f = cache / path.replace("/", "_")
    if not f.exists():
        tmp = f.with_suffix(".part")
        url = (
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
            if path != "index"
            else f"https://huggingface.co/api/datasets/{repo}/revision/{rev}"
        )
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", url, "-o", str(tmp)], check=True
        )
        tmp.replace(f)
    return f


if __name__ == "__main__":
    files = [
        x["rfilename"]
        for x in json.loads(fetch("index").read_text())["siblings"]
        if x["rfilename"].startswith("trace-checks/20261208/parquet/")
        and x["rfilename"].endswith(".parquet")
    ]
    assert len(files) == 69
    with ThreadPoolExecutor(6) as pool:
        paths = list(
            pool.map(fetch, ["corral-mini/20261208-reannotated/traces.jsonl", *files])
        )
    from corral.epistemic_analysis.patterns import MOTIFS

    base = Path(__file__).resolve().parents[1] / "outputs"
    out = base / "epistemic"
    out.mkdir(exist_ok=True)
    raw = pd.read_json(paths[0], lines=True)
    counts = pd.DataFrame(raw.after.tolist())
    assert set(counts) == {m.name for m in MOTIFS}
    cols = [n for n in pq.ParquetFile(paths[1]).schema.names if not n.endswith("_json")]
    c = pd.concat(
        [pq.read_table(p, columns=cols).to_pandas() for p in paths[1:]],
        ignore_index=True,
    )
    keys = ["trace_id", "input_fingerprint", "environment", "agent", "model", "level"]
    c.level = c.level.astype(int)
    a = pd.concat([raw[[*keys, "node_count", "edge_count"]], counts], axis=1).merge(
        c, on=keys, validate="1:1"
    )
    keys = ["environment", "agent", "model", "level", "task_id", "execution_id"]
    b = pd.concat(
        [
            pd.read_csv(x, usecols=[*keys, "success", "trial", "tool_calls"])
            for x in (base.parents[2] / "reports").glob("*/mini-v2/trials.csv")
        ],
        ignore_index=True,
    )
    assert len(a) == 4313
    a = a.merge(b, on=keys, how="left", validate="1:1", indicator=True)
    a.loc[a._merge != "both", ["trace_id", *keys]].to_csv(
        out / "unmatched.csv", index=False
    )
    a = a[a._merge == "both"].copy()
    a.success = a.success.astype(bool)
    a.trial = a.trial.astype(int)
    a = a.rename(columns={"trace_id": "graph_id"})
    runs = pd.read_csv(base / "mini_v2_plot_data.csv")
    a = a.merge(
        runs[["model", "family", "generation", "model_label"]].drop_duplicates(),
        on="model",
        validate="m:1",
    )
    assert len(a) == 4305
    labels = [k for k in cols if k.startswith("check_") and k != "check_state"]
    assert (a[labels].eq("present").sum(axis=1) == a.positive_count).all()
    a[
        [
            "graph_id",
            "environment",
            "agent",
            "model",
            "family",
            "generation",
            "model_label",
            "level",
            "task_id",
            "trial",
            "success",
            "node_count",
            "edge_count",
            "requires_review",
            "source_requires_review",
            "positive_count",
            *counts.columns,
            *labels,
            "tool_calls",
        ]
    ].to_csv(out / "annotated.csv", index=False)
