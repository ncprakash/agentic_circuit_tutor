"""Self-test for the evaluation harness. No API key, no network, ~1 second.

An evaluation you have not tested is just a number generator. This file proves
three things before you trust any measured result:

  1. ORACLE      - hand-built perfect graphs must score 100% on every metric.
                   If they do not, the bug is in physics.py or in the scoring,
                   not in the model. This is how the battery-edge bug in
                   physics.py was found.
  2. SENSITIVITY - deliberately corrupted graphs must score wrong. A metric
                   that cannot fail is not measuring anything.
  3. GAMEABILITY - a system that always answers "uncertain" must look bad on
                   at least one metric, or the metric set can be gamed.

    python -m eval.test_harness
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from backend.physics import verify_circuit
from eval.run_eval import (
    aggregate,
    component_counts,
    prf,
    score_run,
    self_consistency,
    switch_states,
)

DATASET = Path(__file__).resolve().parent / "dataset.json"

passed = 0
failed: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed.append(name)
        print(f"  FAIL  {name}  {detail}")


def close(a, b, tol=1e-6) -> bool:
    return a is not None and abs(a - b) < tol


# ------------------------------------------------------- graph-building helpers


def comp(cid, ctype, a, b, state=None):
    return {
        "id": cid,
        "type": ctype,
        "terminals": [a, b],
        "state": state,
        "confidence": 0.9,
        "evidence": "",
        "label": ctype,
    }


def graph(nodes, components, pos, neg, notes=None):
    return {
        "nodes": nodes,
        "components": components,
        "battery_positive_node": pos,
        "battery_negative_node": neg,
        "notes": notes or [],
    }


def as_run(g, llm_calls=4, seconds=30.0):
    return {
        "graph": g,
        "verification": verify_circuit(g),
        "llm_calls": llm_calls,
        "seconds": seconds,
    }


# Perfect graphs, one per labelled case.
ORACLE = {
    "c1_closed_switch": graph(
        ["N1", "N2", "N3"],
        [
            comp("B1", "battery", "N1", "N3"),
            comp("S1", "switch", "N1", "N2", "closed"),
            comp("L1", "bulb", "N2", "N3"),
        ],
        "N1",
        "N3",
    ),
    "c2_open_switch": graph(
        ["N1", "N2", "N3"],
        [
            comp("B1", "battery", "N1", "N3"),
            comp("S1", "switch", "N1", "N2", "open"),
            comp("L1", "bulb", "N2", "N3"),
        ],
        "N1",
        "N3",
    ),
    "c3_series_bulbs": graph(
        ["N1", "N2", "N3"],
        [
            comp("B1", "battery", "N1", "N3"),
            comp("L1", "bulb", "N1", "N2"),
            comp("L2", "bulb", "N2", "N3"),
        ],
        "N1",
        "N3",
    ),
    "c4_parallel_bulbs": graph(
        ["N1", "N2"],
        [
            comp("B1", "battery", "N1", "N2"),
            comp("L1", "bulb", "N1", "N2"),
            comp("L2", "bulb", "N1", "N2"),
        ],
        "N1",
        "N2",
    ),
    # Ambiguous crossing: polarity is unreadable, so there are no endpoints
    # to search between and the only honest verdict is "uncertain".
    "c5_ambiguous_crossing": graph(
        ["N1", "N2", "N3", "N4"],
        [
            comp("B1", "battery", "N1", "N2"),
            comp("L1", "bulb", "N3", "N4"),
        ],
        None,
        None,
        ["Wire crossing has no junction dot; battery polarity is unmarked."],
    ),
}


# ----------------------------------------------------------------------- tests


def test_oracle(cases):
    print("\n1. ORACLE - perfect graphs must score 100% on every metric")
    scores = [score_run(c, as_run(ORACLE[c["id"]])) for c in cases]
    agg = aggregate(scores)

    check("verdict accuracy is 1.00", close(agg["verdict_accuracy"], 1.0),
          f"got {agg['verdict_accuracy']}")
    check("component F1 is 1.00", close(agg["component_f1"], 1.0),
          f"got {agg['component_f1']}")
    check("switch accuracy is 1.00", close(agg["switch_accuracy"], 1.0),
          f"got {agg['switch_accuracy']}")
    check("bulb-path accuracy is 1.00", close(agg["bulb_path_accuracy"], 1.0),
          f"got {agg['bulb_path_accuracy']}")
    check("node MAE is 0.00", close(agg["node_mae"], 0.0),
          f"got {agg['node_mae']}")
    check("correct abstention is 1.00", close(agg["correct_abstention_rate"], 1.0),
          f"got {agg['correct_abstention_rate']}")
    check("false abstention is 0.00", close(agg["false_abstention_rate"], 0.0),
          f"got {agg['false_abstention_rate']}")


def test_sensitivity(by_id):
    print("\n2. SENSITIVITY - corrupted graphs must score wrong")

    # The open switch in c2, relabelled closed. This is the exact failure the
    # project exists to catch, and it must not score as correct.
    g = graph(
        ["N1", "N2", "N3"],
        [
            comp("B1", "battery", "N1", "N3"),
            comp("S1", "switch", "N1", "N2", "closed"),
            comp("L1", "bulb", "N2", "N3"),
        ],
        "N1",
        "N3",
    )
    s = score_run(by_id["c2_open_switch"], as_run(g))
    check("open switch read as closed -> verdict wrong", s["verdict_correct"] is False)
    check("open switch read as closed -> switch accuracy 0.00",
          close(s["switch_accuracy"], 0.0), f"got {s['switch_accuracy']}")
    check("open switch read as closed -> verdict is closed_path",
          s["verdict"] == "closed_path", f"got {s['verdict']}")

    # Battery treated as a conductor. Before the SOURCE_TYPES fix in physics.py,
    # BFS hopped straight through the battery and every circuit looked complete.
    v = verify_circuit(ORACLE["c2_open_switch"])
    path = next(c for c in v["checks"] if c["name"] == "battery_terminal_path")
    check("battery is not a traversable edge", path["result"] == "no_complete_path",
          f"got {path['result']}")

    # A hallucinated extra bulb must cost precision but not recall.
    truth = Counter({"battery": 1, "bulb": 1, "switch": 1})
    pred = Counter({"battery": 1, "bulb": 2, "switch": 1})
    p, r, f1 = prf(pred, truth)
    check("hallucinated component -> precision 0.75", close(p, 0.75), f"got {p}")
    check("hallucinated component -> recall 1.00", close(r, 1.0), f"got {r}")
    check("hallucinated component -> F1 0.857", close(f1, 6 / 7), f"got {f1}")

    # A missed component must cost recall but not precision.
    p2, r2, _ = prf(Counter({"battery": 1, "bulb": 1}), truth)
    check("missed component -> precision 1.00", close(p2, 1.0), f"got {p2}")
    check("missed component -> recall 0.667", close(r2, 2 / 3), f"got {r2}")

    # An uncertain switch state must propagate to an uncertain verdict.
    g_unc = graph(
        ["N1", "N2", "N3"],
        [
            comp("B1", "battery", "N1", "N3"),
            comp("S1", "switch", "N1", "N2", "uncertain"),
            comp("L1", "bulb", "N2", "N3"),
        ],
        "N1",
        "N3",
    )
    check("uncertain switch -> uncertain verdict",
          verify_circuit(g_unc)["status"] == "uncertain")

    # Wrong node count must show up in MAE even when the verdict is right.
    g_split = graph(
        ["N1", "N2", "N3", "N4", "N5"],
        ORACLE["c1_closed_switch"]["components"],
        "N1",
        "N3",
    )
    s_split = score_run(by_id["c1_closed_switch"], as_run(g_split))
    check("over-split nodes -> node error 2", s_split["node_abs_error"] == 2,
          f"got {s_split['node_abs_error']}")
    check("over-split nodes -> verdict still correct", s_split["verdict_correct"])


def test_gameability(cases):
    print("\n3. GAMEABILITY - always answering 'uncertain' must look bad")
    always_uncertain = [
        {
            "verdict": "uncertain",
            "verdict_correct": c["expected_verdict"] == "uncertain",
            "component_precision": 1.0,
            "component_recall": 1.0,
            "component_f1": 1.0,
            "switch_accuracy": None,
            "node_abs_error": 0,
            "bulb_path_correct": True,
            "abstained": True,
            "should_abstain": c["expected_verdict"] == "uncertain",
            "llm_calls": 4,
            "seconds": 30.0,
        }
        for c in cases
    ]
    agg = aggregate(always_uncertain)
    check("gamed run scores 1.00 correct abstention (the trap)",
          close(agg["correct_abstention_rate"], 1.0),
          f"got {agg['correct_abstention_rate']}")
    check("gamed run is caught by false abstention 1.00",
          close(agg["false_abstention_rate"], 1.0),
          f"got {agg['false_abstention_rate']}")
    check("gamed run has poor verdict accuracy",
          agg["verdict_accuracy"] < 0.5, f"got {agg['verdict_accuracy']}")


def test_self_consistency():
    print("\n4. SELF-CONSISTENCY - agreement across repeats")
    sc = self_consistency(
        {
            "a": ["closed_path", "closed_path", "uncertain"],   # 2/3
            "b": ["no_complete_path", "no_complete_path"],      # 2/2
        }
    )
    check("mixed and stable cases average to 0.833", close(sc, (2 / 3 + 1.0) / 2),
          f"got {sc}")
    check("a single run yields no score", self_consistency({"a": ["x"]}) is None)


def test_scoring_conventions(by_id):
    print("\n5. CONVENTIONS - scoring must not depend on model-chosen names")
    renamed = graph(
        ["A", "B", "C"],
        [
            comp("component_7", "battery", "A", "C"),
            comp("sw_main", "switch", "A", "B", "closed"),
            comp("lamp_x", "bulb", "B", "C"),
        ],
        "A",
        "C",
    )
    s = score_run(by_id["c1_closed_switch"], as_run(renamed))
    check("different component IDs still score 1.00 F1",
          close(s["component_f1"], 1.0), f"got {s['component_f1']}")
    check("different node names still give the correct verdict", s["verdict_correct"])

    # Wires are a prompt-level representation choice, not a detection.
    with_wires = dict(ORACLE["c1_closed_switch"])
    with_wires["components"] = ORACLE["c1_closed_switch"]["components"] + [
        comp("W1", "wire", "N1", "N2"),
        comp("W2", "wire", "N2", "N3"),
    ]
    check("wires are excluded from component scoring",
          component_counts(with_wires) == Counter({"battery": 1, "bulb": 1, "switch": 1}),
          f"got {dict(component_counts(with_wires))}")

    # Cases with no switches must not drag the switch average down.
    s3 = score_run(by_id["c3_series_bulbs"], as_run(ORACLE["c3_series_bulbs"]))
    check("a case with no switches scores switch accuracy as None",
          s3["switch_accuracy"] is None, f"got {s3['switch_accuracy']}")
    check("switch_states ignores non-switch components",
          switch_states(ORACLE["c3_series_bulbs"]) == Counter())


def main() -> int:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
    by_id = {c["id"]: c for c in cases}

    print(f"Harness self-test - {len(cases)} labelled cases, no API key needed")
    test_oracle(cases)
    test_sensitivity(by_id)
    test_gameability(cases)
    test_self_consistency()
    test_scoring_conventions(by_id)

    total = passed + len(failed)
    print(f"\n{'=' * 62}")
    if failed:
        print(f"{len(failed)} of {total} checks FAILED:")
        for name in failed:
            print(f"  - {name}")
        print("\nDo not trust any measured result until these pass.")
        return 1
    print(f"All {total} checks passed. The harness and physics.py agree on")
    print("every labelled case, corrupted graphs are detected, and the metric")
    print("set cannot be gamed by always answering 'uncertain'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
