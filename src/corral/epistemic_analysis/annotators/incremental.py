"""Append passage-cited Gemma annotations to an immutable transcript prefix."""

from copy import deepcopy
from dataclasses import replace

from corral.epistemic_analysis.pipeline import annotate_trace
from corral.epistemic_analysis.schema import content_hash

from .generative import GenerativeGraphExtractor
from .passages import PASSAGE_CHARS


class _IncrementalExtractor(GenerativeGraphExtractor):
    def __init__(self, client, previous):
        super().__init__(client, short_citations=True)
        self.previous = previous
        self.start = len(previous["messages"])
        self.old_ids = {n["node_id"] for n in previous["nodes"]}
        self.prompts = dict(self.prompts)
        self.prompts["nodes"] += (
            "\nThe earlier graph is fixed. Annotate only the new messages. "
            "earlier_nodes gives context for interpreting references."
        )
        self.prompts["edges"] += (
            "\nThe earlier graph is fixed. Generate only links touching at least one "
            "new node. Check both directions between earlier and new nodes, and links "
            "among the new nodes. Cite the new material that establishes each link. "
            "You may also cite the supplied earlier passages."
        )

    def backend(self, *, stop_at_submission=False):
        backend = super().backend(stop_at_submission=stop_at_submission)
        return replace(
            backend,
            provenance={
                **backend.provenance,
                "extraction": "incremental_passage_graph_v1",
            },
        )

    async def _generate(self, stage, model, state, targets):
        messages = state["messages"]
        fresh = [m for m in messages if m["msg_idx"] >= self.start]
        if not fresh:
            return []
        state = {**state, "messages": fresh}
        visible = {pid for m in fresh for pid in m["passages"]}
        fresh_ids = set(visible)
        if stage == "nodes":
            targets = [i for i in targets if i >= self.start]
            state["earlier_nodes"] = [
                {
                    "node_id": n["node_id"],
                    "type": n["type"],
                    "time": n["time"],
                    "text": n["text"][:PASSAGE_CHARS],
                }
                for n in self.previous["nodes"]
            ]
        else:
            if all(n["node_id"] in self.old_ids for n in state["nodes"]):
                return []
            old_passages = {
                pid: q
                for m in messages
                if m["msg_idx"] < self.start
                for pid, q in m["passages"].items()
            }
            cited = dict(state.get("earlier_passages", {}))
            for n in state["nodes"]:
                n["new"] = n["node_id"] not in self.old_ids
                if not n["new"]:
                    for pid in n["passage_ids"]:
                        if pid in old_passages:
                            cited[pid] = old_passages[pid]
            state["earlier_passages"] = cited
            visible.update(cited)
        items = await super()._generate(stage, model, state, targets)
        accepted = []
        for item in items:
            ids = item.get("passage_ids") if isinstance(item, dict) else None
            if not isinstance(ids, list) or not all(isinstance(p, str) for p in ids):
                continue
            if not set(ids) <= visible or not fresh_ids.intersection(ids):
                continue
            if (
                stage == "edges"
                and item.get("src") in self.old_ids
                and item.get("dst") in self.old_ids
            ):
                continue
            accepted.append(item)
        return accepted

    async def extract_nodes(self, **kwargs):
        new, warnings = await super().extract_nodes(**kwargs)
        next_id = max((int(i[1:]) for i in self.old_ids), default=0) + 1
        for offset, node in enumerate(new):
            if node["time"] < self.start:
                raise ValueError("Incremental node outside the update")
            node["node_id"] = f"N{next_id + offset}"
        return [*deepcopy(self.previous["nodes"]), *new], warnings

    async def extract_edges(self, **kwargs):
        new, warnings = await super().extract_edges(**kwargs)
        return [*deepcopy(self.previous["edges"]), *new], warnings


async def extend_graph(trace, config, previous, client):
    """Extend a saved short-citation graph with new messages and incident edges."""
    start = len(previous["messages"])
    if (
        trace.messages[:start] != previous["messages"]
        or trace.message_sources[:start] != previous["message_sources"]
    ):
        raise ValueError(
            "Saved messages and their source mappings must be an exact prefix"
        )
    if len(trace.messages) <= start or len(trace.messages) > config.window:
        raise ValueError(
            "An update needs new messages and all earlier endpoints in the graph window"
        )
    p = previous["provenance"]
    if p["extraction"] not in {
        "generate_passage_cited_graph_v1",
        "incremental_passage_graph_v1",
    }:
        raise ValueError("Expected a passage-cited graph")
    if (
        config.model != p["model"]
        or config.tool_output_max_chars != p["tool_output_max_chars"]
    ):
        raise ValueError("Saved graph uses a different model or tool-output view")
    extractor = _IncrementalExtractor(client, previous)
    graph = await annotate_trace(
        trace, extractor.backend(stop_at_submission=p["stop_at_submission"]), config
    )
    if (
        graph.annotation_status != "complete"
        or graph.annotation_view["messages"][:start]
        != previous["annotation_view"]["messages"]
    ):
        raise ValueError("Incremental update differs from the saved evidence view")
    old_nodes = {n["node_id"]: n for n in previous["nodes"]}
    if not set(old_nodes) <= {n["node_id"] for n in graph.nodes}:
        raise ValueError("Incremental update lost an earlier node")
    for pos, n in enumerate(graph.nodes):
        if n["node_id"] in old_nodes:
            old = old_nodes[n["node_id"]]
            if any(old[k] != n[k] for k in ("type", "time", "text", "support")):
                raise ValueError("Incremental update changed an earlier node")
            # Evidence metadata also retains the source identity of its first review.
            graph.nodes[pos] = deepcopy(old)
        elif n["time"] < start:
            raise ValueError("Unexpected new node in the frozen prefix")
    if graph.edges[: len(previous["edges"])] != previous["edges"]:
        raise ValueError("Incremental update changed an earlier edge")
    graph.provenance["parent_graph_hash"] = content_hash(
        [previous["nodes"], previous["edges"]]
    )
    graph.provenance["first_new_message"] = start
    return graph
