"""Aggregate results/eval.json into the numbers used in the Q3 slides -> results/eval_stats.json.

Run from the project root:  python -m polystore.stats
"""
import json
from collections import defaultdict
from statistics import mean

from config import RESULTS_DIR

data = json.loads((RESULTS_DIR / "eval.json").read_text())
Q = data["questions"]


def runs_of(pred):
    return [r for q in Q for t in q["trees"] if pred(q, t) for r in t["runs"]]


def acc(runs):
    return (sum(r["correct"] for r in runs), len(runs))


stats = {"model": data["model"], "repeats": data["repeats"], "n_questions": len(Q),
         "n_semantic": sum(q["semantic"] for q in Q), "trees": {}, "per_question": [], "decomposer": {}}

for name in ["hand-A", "hand-B", "hand-C", "hand-D"]:
    rs = runs_of(lambda q, t: t["name"] == name)
    sem = runs_of(lambda q, t: t["name"] == name and q["semantic"])
    stru = runs_of(lambda q, t: t["name"] == name and not q["semantic"])
    stats["trees"][name] = {
        "correct": acc(rs), "semantic": acc(sem), "structured": acc(stru),
        "tokens": round(mean(r["tokens"] for r in rs)), "seconds": round(mean(r["seconds"] for r in rs), 1),
        "llm_calls": round(mean(r["llm_calls"] for r in rs), 1),
        "recall": round(mean(r["recall"] for r in rs), 2), "precision": round(mean(r["precision"] for r in rs), 2),
    }

llm_all = runs_of(lambda q, t: t["kind"] == "llm")
llm_top = runs_of(lambda q, t: t["name"] == "llm-1")
n_cand = sum(1 for q in Q for t in q["trees"] if t["kind"] == "llm")
n_invalid = sum(1 for q in Q for t in q["trees"] if t["kind"] == "llm" and t.get("error"))
shapes = defaultdict(int)
for q in Q:
    for t in q["trees"]:
        if t["kind"] == "llm" and t["shape"]:
            shapes[t["shape"]] += 1
stats["decomposer"] = {
    "candidates": n_cand, "invalid": n_invalid, "all_runs": acc(llm_all), "top1": acc(llm_top),
    "tokens_per_question": round(mean(q["decomposer"]["tokens"] for q in Q)),
    "shapes": dict(sorted(shapes.items(), key=lambda kv: -kv[1])),
    "uses_compute": sum(v for k, v in shapes.items() if k.startswith("Compute")),
}

# per question: which trees were correct in every run
oracle_hand = oracle_any = 0
agree = total_pairs = 0
for q in Q:
    row = {"id": q["id"], "semantic": q["semantic"], "question": q["question"], "cells": {}}
    any_hand = any_tree = False
    for t in q["trees"]:
        marks = [r["correct"] for r in t["runs"]]
        row["cells"][t["name"]] = marks if t["runs"] else None
        if len(marks) >= 2:
            total_pairs += 1
            agree += len(set(marks)) == 1
        ok = bool(marks) and all(marks)
        if ok and t["kind"] == "hand":
            any_hand = True
        if ok:
            any_tree = True
    oracle_hand += any_hand
    oracle_any += any_tree
    row["any_hand_correct"], row["any_correct"] = any_hand, any_tree
    stats["per_question"].append(row)
stats["oracle_hand"] = oracle_hand
stats["oracle_any"] = oracle_any
stats["repeat_agreement"] = (agree, total_pairs)

# best single fixed hand tree (by questions always correct)
best = {}
for name in ["hand-A", "hand-B", "hand-C", "hand-D"]:
    best[name] = sum(1 for row in stats["per_question"] if row["cells"].get(name) and all(row["cells"][name]))
stats["questions_always_correct"] = best
stats["decomposer"]["top1_questions_always_correct"] = sum(
    1 for row in stats["per_question"] if row["cells"].get("llm-1") and all(row["cells"]["llm-1"]))

all_runs = runs_of(lambda q, t: True)
stats["total_runs"] = len(all_runs)
stats["total_tokens"] = sum(r["tokens"] for r in all_runs) + sum(q["decomposer"]["tokens"] for q in Q)
stats["total_tokens_m"] = round(stats["total_tokens"] / 1e6, 1)

out = RESULTS_DIR / "eval_stats.json"
out.write_text(json.dumps(stats, indent=2))
print(json.dumps({k: v for k, v in stats.items() if k != "per_question"}, indent=2))
for row in stats["per_question"]:
    cells = "  ".join(f"{k[-6:]}:" + ("-" if v is None else "".join("o" if x else "x" for x in v))
                      for k, v in row["cells"].items())
    print(row["id"], "sem" if row["semantic"] else "str", cells)
