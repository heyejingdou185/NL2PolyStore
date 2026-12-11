"""Run an IR plan: validate -> execute steps in dependency order -> merge on product_id."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from adapters import connect
from validator import ValidationError, locate_field, validate

ROOT = Path(__file__).parent


def execute(order, adapters, schema):
    """Run each step, passing upstream product_ids down the chain. Return {step_id: ids}."""
    results = {}
    for step in order:
        sid = step["id"]
        source = step["source"]
        engine = schema["sources"][source]["engine"]

        dep = step.get("depends_on")
        upstream = results[dep] if dep else None
        if upstream == set():
            results[sid] = set()
            print(f"[{sid}] {engine:<8} skipped (upstream empty)")
            continue

        adapter = adapters[source]
        query, ids = adapter.query(step["filter"], upstream)
        results[sid] = ids
        print(f"[{sid}] {engine:<8} {query}")
        print(f"             -> {sorted(ids)}")
    return results


def merge(results, ir, adapters, schema):
    """Intersect all step results, then fetch output fields from their owning sources."""
    key = schema["join_key"]

    # keep only product_ids returned by every step
    step_results = list(results.values())
    ids = step_results[0]
    for step_ids in step_results[1:]:
        ids = ids & step_ids

    rows = {}
    for pid in ids:
        rows[pid] = {key: pid}

    # group output fields by source, so each source is queried once
    by_source = defaultdict(list)
    for f in ir.get("output", []):
        if f != key:
            source = locate_field(schema, f)
            by_source[source].append(f)

    if ids:
        for source, fields in by_source.items():
            fetched = adapters[source].fetch(ids, fields)
            for pid, values in fetched.items():
                rows[pid].update(values)
    return [rows[pid] for pid in sorted(rows)]


def format_line(cells, widths):
    padded = []
    for cell, width in zip(cells, widths):
        padded.append(str(cell).ljust(width))
    return "  ".join(padded)


def print_table(rows, columns):
    if not rows:
        print("(no results)")
        return

    widths = []
    for col in columns:
        width = len(col)
        for row in rows:
            width = max(width, len(str(row.get(col))))
        widths.append(width)

    print(format_line(columns, widths))
    for row in rows:
        cells = [row.get(col) for col in columns]
        print(format_line(cells, widths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", help="path to an IR JSON file")
    args = parser.parse_args()

    schema = json.loads((ROOT / "schema.json").read_text())
    ir = json.loads(Path(args.ir).read_text())
    print("== IR ==")
    print(json.dumps(ir, indent=2, ensure_ascii=False))

    print("\n== Validate ==")
    try:
        order = validate(ir, schema)
    except ValidationError as e:
        print("REJECTED:")
        for err in e.errors:
            print(f"  - {err}")
        sys.exit(1)
    step_ids = [s["id"] for s in order]
    print("OK, order:", " -> ".join(step_ids))

    print("\n== Execute ==")
    adapters = connect(schema)
    results = execute(order, adapters, schema)

    print("\n== Merge (intersect on product_id) ==")
    rows = merge(results, ir, adapters, schema)

    key = schema["join_key"]
    columns = [key]
    for f in ir.get("output", []):
        if f != key:
            columns.append(f)
    print_table(rows, columns)


if __name__ == "__main__":
    main()
