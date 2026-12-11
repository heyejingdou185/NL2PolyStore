"""Evaluate execution trees on the SPJ question set.

For each question: run the four hand-written trees (A-D) and the LLM decomposer's candidates,
each `--repeats` times, and score the answer (set of (product_id, review_id) pairs) against gold.
Results are written after every run to results/eval.json, so a partial run is kept.

Run from the project root:
  python -m polystore.evaluate                 # all questions, 2 repeats
  python -m polystore.evaluate --only Q1 --repeats 1
  python -m polystore.evaluate --summary       # print tables from results/eval.json
"""
import argparse
import json
import time
from collections import defaultdict

from config import OPENAI_MODEL, RESULTS_DIR, require_openai_key
from polystore.decomposer import Decomposer
from polystore.hand_trees import HAND_TREES
from polystore.questions import QUESTIONS
from polystore.tree import Executor, LeafFailed, shape

OUT = RESULTS_DIR / "eval.json"


def run_tree(tree, translators, gold):
    executor = Executor(translators)
    start = time.time()
    try:
        rows, error = executor.run(tree), None
    except LeafFailed as e:
        rows, error = [], str(e)
    seconds = round(time.time() - start, 1)
    answer = {(str(r.get("product_id")), str(r.get("review_id"))) for r in rows}
    gold = {tuple(g) for g in gold}
    calls = [t for t in executor.trace if t["step"] in ("leaf", "compute")]
    return {
        "answer": sorted(answer),
        "correct": answer == gold,
        "precision": round(len(answer & gold) / len(answer), 3) if answer else (1.0 if not gold else 0.0),
        "recall": round(len(answer & gold) / len(gold), 3) if gold else 1.0,
        "error": error,
        "seconds": seconds,
        "llm_calls": sum(t["llm_calls"] for t in calls),
        "tokens": sum(t["tokens"] for t in calls),
        "trace": executor.trace,
    }


def save(data):
    RESULTS_DIR.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, default=str))


def evaluate(questions, repeats):
    from polystore.translators import make_translators
    translators = make_translators()
    decomposer = Decomposer()
    data = {"model": OPENAI_MODEL, "repeats": repeats, "questions": []}
    for q in questions:
        print(f"\n== {q['id']}: {q['question']}\n   gold {q['gold']}", flush=True)
        candidates, dcost = decomposer(q["question"])
        record = {"id": q["id"], "question": q["question"], "semantic": q["semantic"], "gold": q["gold"],
                  "decomposer": dcost, "trees": []}
        data["questions"].append(record)

        trees = [(f"hand-{n}", "hand", make(q), None) for n, make in HAND_TREES.items()]
        for c in candidates:
            trees.append((f"llm-{c['rank']}", "llm", c["tree"],
                          {"rationale": c["rationale"], "steps": c["steps"], "error": c["error"]}))

        for name, kind, tree, meta in trees:
            entry = {"name": name, "kind": kind, "shape": shape(tree) if tree else None, "runs": []}
            if meta:
                entry.update(meta)
            record["trees"].append(entry)
            if tree is None:
                print(f"   {name:7} invalid plan: {meta['error']}", flush=True)
                save(data)
                continue
            for i in range(repeats):
                run = run_tree(tree, translators, q["gold"])
                entry["runs"].append(run)
                save(data)
                print(f"   {name:7} run {i + 1}: {'OK ' if run['correct'] else 'BAD'} "
                      f"P={run['precision']} R={run['recall']} {run['tokens']} tok {run['seconds']}s  "
                      f"{entry['shape']}{'  ERR ' + run['error'][:80] if run['error'] else ''}", flush=True)
    return data


def summary(data):
    rows = defaultdict(lambda: {"runs": 0, "correct": 0, "tokens": 0, "seconds": 0.0, "calls": 0, "errors": 0})
    by_q = []
    for q in data["questions"]:
        per = {}
        for t in q["trees"]:
            runs = t["runs"]
            key = t["name"] if t["kind"] == "hand" else "llm (all candidates)"
            for r in runs:
                s = rows[key]
                s["runs"] += 1
                s["correct"] += r["correct"]
                s["tokens"] += r["tokens"]
                s["seconds"] += r["seconds"]
                s["calls"] += r["llm_calls"]
                s["errors"] += bool(r["error"])
            per[t["name"]] = [r["correct"] for r in runs] if runs else None
        by_q.append((q["id"], q["semantic"], per, len([t for t in q["trees"] if t["kind"] == "llm"]),
                     len([t for t in q["trees"] if t["kind"] == "llm" and t.get("error")])))

    print(f"model {data['model']}, repeats {data['repeats']}\n")
    print(f"{'tree':22} {'acc':>9} {'tokens':>8} {'calls':>6} {'sec':>6} {'errors':>6}")
    for k in sorted(rows):
        s = rows[k]
        n = s["runs"] or 1
        print(f"{k:22} {s['correct']:>3}/{s['runs']:<5} {s['tokens'] / n:>8.0f} {s['calls'] / n:>6.1f} "
              f"{s['seconds'] / n:>6.1f} {s['errors']:>6}")

    print("\nper question (each mark = one run; o correct, x wrong, - invalid plan)")
    names = ["hand-A", "hand-B", "hand-C", "hand-D", "llm-1", "llm-2", "llm-3"]
    print(f"{'q':5}{'kind':5}" + "".join(f"{n:>9}" for n in names))
    for qid, sem, per, n_llm, n_bad in by_q:
        cells = []
        for n in names:
            v = per.get(n, "")
            cells.append("-" if v is None else "".join("o" if x else "x" for x in v) if v != "" else "")
        print(f"{qid:5}{'sem' if sem else 'str':5}" + "".join(f"{c:>9}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(json.loads(OUT.read_text()))
        return
    require_openai_key()
    qs = [q for q in QUESTIONS if not args.only or q["id"] in args.only]
    summary(evaluate(qs, args.repeats))


if __name__ == "__main__":
    main()
