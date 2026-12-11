# CP683 Demo: Cross-Database Query via JSON IR

A JSON IR plan is validated, split into steps, and dispatched to three different databases.
Each adapter translates its step into a native query. Results are merged on `product_id`.

| Source     | Engine  | Type        | Native query            |
| ---------- | ------- | ----------- | ----------------------- |
| `products` | SQLite  | relational  | SQL                     |
| `reviews`  | MongoDB | document    | `distinct` with filter  |
| `ratings`  | Redis   | key-value   | `ZRANGEBYSCORE` on a sorted set |

## Setup

```bash
brew install redis            # MongoDB must also be installed
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
./dbs.sh start                               # start mongod and redis-server
.venv/bin/python init_db.py                  # reset and load A/B/C data
.venv/bin/python pipeline.py ir/benchmark.json
.venv/bin/python pipeline.py ir/invalid_field.json   # rejected before execution
./dbs.sh stop
```

Expected result for the benchmark: `A  Headphones  blue  4.5`.

## Examples

| IR file | What it shows | Expected |
| --- | --- | --- |
| `benchmark.json` | blue + positive review + stars >= 4 | A |
| `ratings_first.json` | same question, plan starts from Redis instead of SQLite | A |
| `invalid_field.json` | unknown field | rejected before execution |

## Files

- `schema.json`: sources, fields, types, and allowed ops per field. Shared by the validator and (later) the AI planner.
- `ir/`: hand-written IR plans.
- `validator.py`: rejects unknown sources/fields, unsupported ops, wrong value types, bad `depends_on`, and cycles.
- `adapters.py`: one adapter per engine; `query()` filters, `fetch()` loads output fields.
- `pipeline.py`: validate, execute in dependency order, merge, print each step.
- `init_db.py`: synthetic data.
- `dbs.sh`: start/stop MongoDB and Redis.

## Data

`data/` holds the on-disk storage of the three databases. It is generated, not source:
`init_db.py` defines the synthetic data, and deleting `data/` then re-running
`./dbs.sh start` and `init_db.py` rebuilds it exactly.

| Path          | Database | Content |
| ------------- | -------- | ------- |
| `products.db` | SQLite   | products table (the whole database is this one file) |
| `mongo/`      | MongoDB  | data directory holding the reviews collection |
| `dump.rdb`    | Redis    | snapshot of the ratings, written on `./dbs.sh stop` |
| `mongod.log`  | MongoDB  | server log |

To change the data, edit `init_db.py` and re-run it. New colors or sentiment labels
must also be added to the `values` lists in `schema.json`, or the validator rejects them.

## IR format

```json
{
  "steps": [
    {"id": "s1", "source": "products", "filter": {"field": "color", "op": "=", "value": "blue"}},
    {"id": "s2", "source": "reviews", "filter": {"field": "sentiment", "op": "=", "value": "positive"}, "depends_on": "s1"}
  ],
  "merge": {"on": "product_id", "strategy": "intersect"},
  "output": ["product_id", "name", "color"]
}
```

A step with `depends_on` only considers the product_ids returned by that upstream step.
If the upstream result is empty, the step is skipped.

## Not yet done

- AI generation of IR from natural language
- Multiple filters per step, `depends_on` with several parents
