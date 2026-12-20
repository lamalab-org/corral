"""Small counterexamples for the structural agreement calculation."""

from reports.human_annotation.agreement import align, compare, graph, matched_edges


def test_source_message_matters_but_quote_id_and_offset_do_not():
    node = {
        "node_id": "a",
        "type": "H",
        "time": 0,
        "text": "first",
        "support": [{"quote": "first", "start": 10, "end": 15}],
    }
    other = {
        "node_id": "b",
        "type": "H",
        "time": 2,
        "text": "second",
        "support": [{"quote": "second", "start": 50, "end": 56}],
    }
    human = {"nodes": [node], "edges": []}
    mini = graph({"nodes": [other], "edges": []})
    assert align(graph(human), mini)[0] == {}
    assert align(graph(human, {"0": 2}), mini)[0] == {"a": "b"}


def test_one_node_cannot_explain_two_different_endpoints():
    human = (
        {"a": (1, "E"), "b": (1, "E"), "c": (2, "J"), "d": (3, "J")},
        {("a", "c", "informs"), ("b", "d", "informs")},
    )
    mini = (
        {"x": (1, "E"), "y": (2, "J"), "z": (3, "J")},
        {("x", "y", "informs"), ("x", "z", "informs")},
    )
    scores = dict(compare(human, mini))
    assert scores["nodes", "E"] == (2, 1, 1)
    assert scores["edges", "informs"] == (2, 2, 1)


def test_ties_use_structure_consistently_across_edges():
    human = (
        {"a": (1, "H"), "b": (1, "H"), "c": (0, "E"), "d": (2, "F")},
        {("c", "a", "informs"), ("a", "d", "submitted_as")},
    )
    mini = (
        {"x": (1, "H"), "y": (1, "H"), "z": (0, "E"), "w": (2, "F")},
        {("z", "y", "informs"), ("y", "w", "submitted_as")},
    )
    best, ordered = align(human, mini)
    assert best["a"] == "y"
    assert len(matched_edges(human[1], mini[1], best)) == 2
    assert not matched_edges(human[1], mini[1], ordered)


def test_direction_and_relation():
    mapping = {"a": "y", "b": "x"}
    human = {
        ("a", "b", label)
        for label in ["informs", "tests", "competes_with", "updates_to", "contradicts"]
    }
    mini = {
        ("x", "y", label)
        for label in ["informs", "tests", "competes_with", "updates_to"]
    }
    mini.add(("y", "x", "submitted_as"))
    assert matched_edges(human, mini, mapping) == {
        ("x", "y", "tests"),
        ("x", "y", "competes_with"),
    }
