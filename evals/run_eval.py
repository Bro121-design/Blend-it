#!/usr/bin/env python3
"""Blend It v4.2 — AI Agent Benchmark Scorer.

Evaluates a directory of agent-produced `*_qa.json` reports against `evals/benchmark_prompts.json`
and prints a deterministic scorecard (first-pass rate, QA errors, dimensional error %).
"""

import argparse
import json
import os
import sys


def score_task(task, qa_data):
    passed_qa = bool(qa_data.get("pass", False))
    sc = qa_data.get("scene", {})
    parts_ok = int(sc.get("part_count", 0)) >= int(task.get("min_parts", 1))

    dim_err_pct = 0.0
    dim_ok = True
    exp = task.get("expected_size_mm")
    if exp is not None:
        got = sorted(float(x) for x in sc.get("size_mm", [0, 0, 0]))
        want = sorted(float(x) for x in exp)
        errs = [abs(g - w) / max(w, 1e-3) * 100.0 for g, w in zip(got, want)]
        dim_err_pct = round(max(errs), 2)
        dim_ok = dim_err_pct <= float(task.get("tolerance_pct", 10.0))

    overall = passed_qa and parts_ok and dim_ok
    return {
        "id": task["id"],
        "overall_pass": overall,
        "qa_pass": passed_qa,
        "error_codes": [e["code"] for e in qa_data.get("errors", [])],
        "parts_ok": parts_ok,
        "part_count": sc.get("part_count", 0),
        "dim_ok": dim_ok,
        "max_dim_err_pct": dim_err_pct,
    }


def main():
    ap = argparse.ArgumentParser(description="Score Blend It AI agent eval outputs")
    ap.add_argument("--bench", default=os.path.join(os.path.dirname(__file__), "benchmark_prompts.json"))
    ap.add_argument("--results-dir", required=True, help="Directory containing <task_id>_qa.json files")
    args = ap.parse_args()

    with open(args.bench, "r", encoding="utf-8") as f:
        bench = json.load(f)

    rows = []
    for task in bench["tasks"]:
        p = os.path.join(args.results_dir, f"{task['id']}_qa.json")
        if not os.path.exists(p):
            rows.append({"id": task["id"], "overall_pass": False, "qa_pass": False, "error_codes": ["MISSING_OUTPUT"], "parts_ok": False, "part_count": 0, "dim_ok": False, "max_dim_err_pct": 100.0})
            continue
        with open(p, "r", encoding="utf-8") as f:
            qa = json.load(f)
        rows.append(score_task(task, qa))

    passed = sum(1 for r in rows if r["overall_pass"])
    total = len(rows)
    print(f"# Blend It Eval Scorecard: {passed}/{total} Passed ({(passed/max(total,1))*100:.1f}%)\n")
    print("| Task | Pass | QA | Parts | Max Dim Err % | Errors |")
    print("| :--- | :--- | :--- | ---: | ---: | :--- |")
    for r in rows:
        print(f"| {r['id']} | {'PASS' if r['overall_pass'] else 'FAIL'} | {'OK' if r['qa_pass'] else 'FAIL'} | {r['part_count']} | {r['max_dim_err_pct']:.1f}% | {','.join(r['error_codes']) or '-'} |")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
