"""CircuitLens evaluation harness.

Measures how well the pipeline recovers a circuit, and whether the agentic zoom
stage actually earns its extra LLM calls, by running two arms over the same
labelled images:

  agentic      full pipeline - inspect, zoom into self-reported uncertain
               regions, then extract the graph using that evidence
  single_pass  one extraction call on the whole image, no inspection, no zoom
               (the baseline the project claims to beat)

Metrics reported per arm
  verdict accuracy     headline: does the final verification verdict match the
                       label (closed_path / no_complete_path / uncertain)
  component P/R/F1     multiset match on component types (IDs are model-generated,
                       so matching is by type and count, never by ID)
  switch accuracy      multiset match on open/closed/uncertain switch states
  bulb-path accuracy   number of bulbs with a complete source path
  node MAE             mean absolute error in node count (topology proxy)
  abstention           correct abstentions on ambiguous cases, and false
                       abstentions on cases that should have been decidable
  cost                 LLM calls and wall-clock seconds per image

With --repeats N each image is run N times and self-consistency is reported:
the share of runs that agree with the modal verdict. These models do not accept
a temperature parameter, so reproducibility is measured, not assumed.

Usage (from the project root, with the venv active):
    python -m eval.run_eval
    python -m eval.run_eval --arms agentic --repeats 3
    python -m eval.run_eval --dataset eval/dataset.json --out eval/results.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from backend.physics import verify_circuit
from backend.recognition import extract_graph
from backend.vision import BudgetExceeded, get_usage, reset_usage, set_budget
from backend.zoom_agent import run_zoom_agent

ROOT = Path(__file__).resolve().parent
# Wires are an optional representation choice in the prompt, so they are not
# scored as component detections.
IGNORED_TYPES = {"wire"}


# ----------------------------------------------------------------- extraction


def component_counts(graph: dict) -> Counter:
    counts = Counter()
    for comp in graph.get("components", []) or []:
        ctype = (comp.get("type") or "unknown").lower()
        if ctype in IGNORED_TYPES:
            continue
        counts[ctype] += 1
    return counts


def switch_states(graph: dict) -> Counter:
    states = Counter()
    for comp in graph.get("components", []) or []:
        if (comp.get("type") or "").lower() == "switch":
            state = (comp.get("state") or "uncertain").lower()
            states[state if state in ("open", "closed") else "uncertain"] += 1
    return states


def predicted_verdict(verification: dict) -> str:
    """Collapse the verification result to one of the three labelled outcomes."""
    if verification.get("status") == "uncertain":
        return "uncertain"
    for check in verification.get("checks", []) or []:
        if check.get("name") == "battery_terminal_path":
            return check.get("result", "uncertain")
    return "uncertain"


def bulbs_with_path(verification: dict) -> int:
    for check in verification.get("checks", []) or []:
        if check.get("name") == "bulb_paths" and isinstance(check.get("result"), list):
            return sum(
                1
                for r in check["result"]
                if r.get("has_complete_source_path_through_bulb")
            )
    return 0


# -------------------------------------------------------------------- scoring


def prf(pred: Counter, truth: Counter) -> tuple[float, float, float]:
    """Micro precision / recall / F1 over two multisets."""
    tp = sum((pred & truth).values())
    fp = sum((pred - truth).values())
    fn = sum((truth - pred).values())
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return precision, recall, f1


def multiset_accuracy(pred: Counter, truth: Counter) -> float | None:
    """Share of the truth multiset that was matched. None when nothing to score."""
    total = sum(truth.values())
    if total == 0:
        return None
    return sum((pred & truth).values()) / total


# ------------------------------------------------------------------- pipeline


def run_arm(image: Image.Image, arm: str, max_regions: int) -> dict:
    started = time.perf_counter()
    before = get_usage()

    if arm == "agentic":
        inspection, zooms = run_zoom_agent(image, max_regions=max_regions)
        graph = extract_graph(image, zooms)
        # 1 inspection call + 1 call per region that was actually re-inspected
        # + 1 graph-extraction call.
        llm_calls = 1 + sum(1 for z in zooms if "reinspection" in z) + 1
    elif arm == "single_pass":
        inspection, zooms = None, []
        graph = extract_graph(image, [])
        llm_calls = 1
    else:
        raise ValueError(f"unknown arm: {arm}")

    verification = verify_circuit(graph)
    after = get_usage()
    return {
        "graph": graph,
        "verification": verification,
        "inspection": inspection,
        "zooms": zooms,
        "llm_calls": llm_calls,
        "seconds": time.perf_counter() - started,
        "input_tokens": after["input_tokens"] - before["input_tokens"],
        "output_tokens": after["output_tokens"] - before["output_tokens"],
        "usd": after["usd"] - before["usd"],
    }


def score_run(case: dict, run: dict) -> dict:
    graph, verification = run["graph"], run["verification"]

    truth_components = Counter(case.get("components", {}))
    truth_switches = Counter(case.get("switch_states", []) or [])

    precision, recall, f1 = prf(component_counts(graph), truth_components)
    verdict = predicted_verdict(verification)
    expected = case["expected_verdict"]

    node_err = None
    if case.get("n_nodes") is not None:
        node_err = abs(len(graph.get("nodes", []) or []) - case["n_nodes"])

    bulb_ok = None
    if case.get("n_bulbs_with_path") is not None:
        bulb_ok = bulbs_with_path(verification) == case["n_bulbs_with_path"]

    return {
        "verdict": verdict,
        "verdict_correct": verdict == expected,
        "component_precision": precision,
        "component_recall": recall,
        "component_f1": f1,
        "switch_accuracy": multiset_accuracy(switch_states(graph), truth_switches),
        "node_abs_error": node_err,
        "bulb_path_correct": bulb_ok,
        "abstained": verdict == "uncertain",
        "should_abstain": expected == "uncertain",
        "llm_calls": run["llm_calls"],
        "seconds": run["seconds"],
        "input_tokens": run.get("input_tokens", 0),
        "output_tokens": run.get("output_tokens", 0),
        "usd": run.get("usd", 0.0),
    }


# ----------------------------------------------------------------- aggregation


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def aggregate(scores: list[dict]) -> dict:
    decidable = [s for s in scores if not s["should_abstain"]]
    ambiguous = [s for s in scores if s["should_abstain"]]

    return {
        "n_cases": len(scores),
        "verdict_accuracy": mean([s["verdict_correct"] for s in scores]),
        "component_precision": mean([s["component_precision"] for s in scores]),
        "component_recall": mean([s["component_recall"] for s in scores]),
        "component_f1": mean([s["component_f1"] for s in scores]),
        "switch_accuracy": mean([s["switch_accuracy"] for s in scores]),
        "bulb_path_accuracy": mean([s["bulb_path_correct"] for s in scores]),
        "node_mae": mean([s["node_abs_error"] for s in scores]),
        # Did it abstain on the cases where abstaining is the right answer?
        "correct_abstention_rate": mean([s["abstained"] for s in ambiguous]),
        # Did it abstain on cases it should have been able to decide?
        "false_abstention_rate": mean([s["abstained"] for s in decidable]),
        "llm_calls_per_image": mean([s["llm_calls"] for s in scores]),
        "seconds_per_image": mean([s["seconds"] for s in scores]),
        "input_tokens_per_image": mean([s.get("input_tokens", 0) for s in scores]),
        "output_tokens_per_image": mean([s.get("output_tokens", 0) for s in scores]),
        "usd_per_image": mean([s.get("usd", 0.0) for s in scores]),
    }


def self_consistency(verdicts_by_case: dict[str, list[str]]) -> float | None:
    """Share of repeat runs agreeing with each case's most common verdict."""
    shares = []
    for verdicts in verdicts_by_case.values():
        if len(verdicts) < 2:
            continue
        modal = Counter(verdicts).most_common(1)[0][1]
        shares.append(modal / len(verdicts))
    return mean(shares)


# -------------------------------------------------------------------- display


ROWS = [
    ("verdict_accuracy", "Verdict accuracy", "pct"),
    ("component_f1", "Component F1", "pct"),
    ("component_precision", "  precision", "pct"),
    ("component_recall", "  recall", "pct"),
    ("switch_accuracy", "Switch-state accuracy", "pct"),
    ("bulb_path_accuracy", "Bulb-path accuracy", "pct"),
    ("node_mae", "Node-count MAE", "num"),
    ("correct_abstention_rate", "Correct abstention", "pct"),
    ("false_abstention_rate", "False abstention", "pct"),
    ("self_consistency", "Self-consistency", "pct"),
    ("llm_calls_per_image", "LLM calls / image", "num"),
    ("seconds_per_image", "Seconds / image", "num"),
    ("input_tokens_per_image", "Input tokens / image", "int"),
    ("output_tokens_per_image", "Output tokens / image", "int"),
    ("usd_per_image", "US$ / image", "usd"),
]


def fmt(value, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "usd":
        return f"${value:.4f}"
    return f"{value:.2f}"


def print_table(summaries: dict[str, dict]) -> None:
    arms = list(summaries)
    width = max(len(label) for _, label, _ in ROWS) + 2

    print()
    print("=" * (width + 14 * len(arms)))
    print("CircuitLens evaluation".ljust(width) + "".join(a.rjust(14) for a in arms))
    print("=" * (width + 14 * len(arms)))
    print("cases".ljust(width) + "".join(str(summaries[a]["n_cases"]).rjust(14) for a in arms))
    print("-" * (width + 14 * len(arms)))
    for key, label, kind in ROWS:
        print(
            label.ljust(width)
            + "".join(fmt(summaries[a].get(key), kind).rjust(14) for a in arms)
        )
    print("=" * (width + 14 * len(arms)))
    print()


# ----------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the CircuitLens pipeline.")
    parser.add_argument("--dataset", default=str(ROOT / "dataset.json"))
    parser.add_argument("--out", default=str(ROOT / "results.json"))
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["agentic", "single_pass"],
        choices=["agentic", "single_pass"],
    )
    parser.add_argument("--max-regions", type=int, default=3)
    parser.add_argument(
        "--repeats", type=int, default=1, help="runs per image, for self-consistency"
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        metavar="USD",
        help="stop before any call that would take total spend past this",
    )
    args = parser.parse_args()

    reset_usage()
    set_budget(args.budget)
    if args.budget is not None:
        print(f"Budget cap: ${args.budget:.2f} - the run stops cleanly if reached.")
    stopped_early = False

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"]
    dataset_dir = Path(args.dataset).resolve().parent

    summaries: dict[str, dict] = {}
    detail: dict[str, list] = {}

    for arm in args.arms:
        scores, verdicts_by_case, per_case = [], {}, []

        for case in cases:
            image_path = dataset_dir / case["image"]
            if not image_path.exists():
                print(f"  [skip] {case['id']}: missing image {image_path}")
                continue

            image = Image.open(image_path).convert("RGB")
            verdicts_by_case[case["id"]] = []

            for attempt in range(args.repeats):
                label = f"{arm}/{case['id']}"
                if args.repeats > 1:
                    label += f" (run {attempt + 1}/{args.repeats})"
                print(f"  running {label} ...", flush=True)
                try:
                    run = run_arm(image, arm, args.max_regions)
                except BudgetExceeded as exc:
                    print(f"\n  [BUDGET] {exc}")
                    stopped_early = True
                    break
                except Exception as exc:
                    print(f"  [error] {label}: {exc}")
                    continue

                score = score_run(case, run)
                score["case_id"] = case["id"]
                verdicts_by_case[case["id"]].append(score["verdict"])
                # Only the first run of each image feeds the headline averages,
                # so repeats do not weight some images more than others.
                if attempt == 0:
                    scores.append(score)
                    per_case.append(
                        {
                            "case_id": case["id"],
                            "expected": case["expected_verdict"],
                            **score,
                        }
                    )

            if stopped_early:
                break

        if not scores:
            print(f"  [warn] arm '{arm}' scored no cases - are the images in place?")
            continue

        summary = aggregate(scores)
        summary["self_consistency"] = self_consistency(verdicts_by_case)
        summary["repeats"] = args.repeats
        summaries[arm] = summary
        detail[arm] = per_case

        if stopped_early:
            break

    if not summaries:
        print(
            "\nNothing was evaluated. Put the labelled images in eval/images/ "
            "with the filenames listed in dataset.json, then re-run."
        )
        return

    print_table(summaries)

    spend = get_usage()
    print(
        f"Spent ${spend['usd']:.4f} over {spend['calls']} calls "
        f"({spend['input_tokens']:,} in / {spend['output_tokens']:,} out tokens)."
    )
    if stopped_early:
        print(
            "Run stopped at the budget cap - the numbers above cover only the "
            "cases that completed. Raise --budget or lower the cost to finish."
        )

    Path(args.out).write_text(
        json.dumps(
            {"summary": summaries, "per_case": detail, "spend": spend,
             "stopped_early": stopped_early},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")

    if "agentic" in summaries and "single_pass" in summaries and not stopped_early:
        a = summaries["agentic"]["verdict_accuracy"]
        s = summaries["single_pass"]["verdict_accuracy"]
        extra = (
            summaries["agentic"]["llm_calls_per_image"]
            - summaries["single_pass"]["llm_calls_per_image"]
        )
        print(
            f"\nAgentic zoom changes verdict accuracy by "
            f"{(a - s) * 100:+.1f} points for {extra:+.1f} extra LLM calls per image."
        )


if __name__ == "__main__":
    main()
