"""Export the NL2PolyStore benchmark database as plain files in dataset/.

  dataset/products.csv          the DuckDB table T (16 rows)
  dataset/polystore.duckdb      the same table as a ready-to-use DuckDB file
  dataset/reviews.json          the MongoDB collection D (30 docs, JSON array for mongoimport)
  dataset/review_labels.json    hand-written topic/polarity labels per review (used only for gold answers)
  dataset/questions.json        the 10 benchmark questions with their gold (product_id, review_id) pairs
  dataset/bench2/               benchmark 2 (restaurants), same layout: restaurants.csv, bench2.duckdb, ...

Needs no running server. Run from the project root:  python -m polystore.export_dataset
"""
import csv
import json

import duckdb

from config import ROOT
from polystore.init_polystore import LABELS, PRODUCTS, REVIEWS
from polystore.questions import QUESTIONS

OUT = ROOT / "dataset"


def main():
    OUT.mkdir(exist_ok=True)
    with open(OUT / "products.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "name", "color", "price"])
        w.writerows(PRODUCTS)

    db = OUT / "polystore.duckdb"
    db.unlink(missing_ok=True)
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE products (product_id VARCHAR PRIMARY KEY, name VARCHAR, color VARCHAR, price DOUBLE)")
        con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)

    (OUT / "reviews.json").write_text(json.dumps(REVIEWS, indent=2))
    (OUT / "review_labels.json").write_text(json.dumps({r: sorted(l) for r, l in LABELS.items()}, indent=2))
    qs = [{"id": q["id"], "question": q["question"], "semantic": q["semantic"],
           "product_condition": q["sql_cond"], "review_condition": q["doc_cond"], "gold": q["gold"]}
          for q in QUESTIONS]
    (OUT / "questions.json").write_text(json.dumps(qs, indent=2))
    print(f"wrote {len(PRODUCTS)} products, {len(REVIEWS)} reviews, {len(qs)} questions to {OUT}")
    export_bench2()


def export_bench2():
    """Benchmark 2 (restaurants) -> dataset/bench2/, same file layout."""
    from polystore.bench2 import data as b2
    from polystore.bench2.questions import QUESTIONS as Q2
    out = OUT / "bench2"
    out.mkdir(exist_ok=True)
    with open(out / "restaurants.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["restaurant_id", "name", "cuisine", "neighborhood", "price"])
        w.writerows(b2.RESTAURANTS)
    b2.init_duckdb(out / "bench2.duckdb")
    (out / "reviews.json").write_text(json.dumps(b2.REVIEWS, indent=2))
    (out / "review_labels.json").write_text(json.dumps({r: sorted(l) for r, l in b2.LABELS.items()}, indent=2))
    qs = [{"id": q["id"], "question": q["question"], "semantic": q["semantic"],
           "restaurant_condition": q["sql_cond"], "review_condition": q["doc_cond"], "gold": q["gold"]}
          for q in Q2]
    (out / "questions.json").write_text(json.dumps(qs, indent=2))
    print(f"wrote {len(b2.RESTAURANTS)} restaurants, {len(b2.REVIEWS)} reviews, {len(qs)} questions to {out}")


if __name__ == "__main__":
    main()
