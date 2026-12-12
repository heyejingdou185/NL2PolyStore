# NL2PolyStore: Query Decomposition Across Independently-Translated Heterogeneous Engines

CP683 Graduate Project, Hao Wu and Kaiyu Li. Final report: `report/final_report.pdf` (LaTeX source `report/final_report.tex`).

One natural-language question is answered over a relational engine (DuckDB) and a document engine
(MongoDB). Each engine keeps its own unmodified NL-to-query translator:

| Engine | Translator | Data |
| --- | --- | --- |
| DuckDB (relational) | [DIN-SQL](https://github.com/MohammadrezaPourreza/Few-shot-NL2SQL-with-prompting) (Pourreza & Rafiei, NeurIPS 2023): NL → SQL | `products(product_id, name, color, price)` |
| MongoDB (document) | [langchain-mongodb Text-to-MQL](https://github.com/langchain-ai/langchain-mongodb) agent: NL → MQL | `reviews {review_id, product_id, stars, text}` |

The code in `polystore/` decomposes the question into NL sub-queries, runs them as a query
execution tree (Leaf, Binding, Combine, Compute, plus a semantic Check), and joins the results on `product_id`.

## Quick start (final submission)

### 1. Download

- Code: https://github.com/heyejingdou185/NL2PolyStore

  ```bash
  git clone --recursive https://github.com/heyejingdou185/NL2PolyStore.git
  cd NL2PolyStore
  ```

  `--recursive` also fetches `third_party/DIN-SQL` (and `third_party/langchain-mongodb`), which are git submodules of the
  unmodified upstream repositories. If you cloned without it, run `git submodule update --init`.
- Database: https://github.com/heyejingdou185/NL2PolyStore/tree/main/dataset (the `dataset/` folder, included in the clone).

### 2. Install

Needs Python 3.11+ and MongoDB Community Server 7+ (macOS: `brew tap mongodb/brew && brew install mongodb-community`;
other systems: https://www.mongodb.com/docs/manual/installation/). DuckDB is a Python package and needs no server.
Nothing needs compiling: the code is plain Python.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then put your OpenAI API key in .env
```

### 3. The database

`dataset/` holds benchmark 1 (products and reviews) used in the report:

| File | Contents |
| --- | --- |
| `products.csv`, `polystore.duckdb` | DuckDB table `products`: 16 products |
| `reviews.json` | MongoDB collection `reviews`: 30 reviews (JSON array) |
| `review_labels.json` | hand-written topic/polarity labels per review; used only to compute gold answers, never loaded into MongoDB |
| `questions.json` | the 10 benchmark questions, their product and review conditions, and gold `(product_id, review_id)` pairs |

`dataset/bench2/` holds benchmark 2 (restaurants and reviews, a second domain with ordinary reviews) in the same layout:
`restaurants.csv` and `bench2.duckdb` (DuckDB table `restaurants`: 16 rows), `reviews.json` (MongoDB collection `reviews`: 32 reviews),
`review_labels.json` and `questions.json` (10 questions with gold `(restaurant_id, review_id)` pairs).

The experiments load the same data with one command (it writes `data/polystore.duckdb` and the MongoDB database `polystore`):

```bash
./dbs.sh start                                   # start a local mongod on port 27017 (data in data/mongo)
.venv/bin/python -m polystore.init_polystore     # benchmark 1: 16 products into DuckDB, 30 reviews into MongoDB
.venv/bin/python -m polystore.bench2.data        # benchmark 2: 16 restaurants into data/bench2.duckdb, 32 reviews into MongoDB db bench2
```

To use the files directly instead:

```bash
mongoimport --db polystore --collection reviews --jsonArray --file dataset/reviews.json
mongoimport --db bench2 --collection reviews --jsonArray --file dataset/bench2/reviews.json
duckdb dataset/polystore.duckdb "SELECT * FROM products"
```

`python -m polystore.export_dataset` regenerates `dataset/` from the source data in `polystore/init_polystore.py` and `polystore/bench2/data.py`.

### 4. Run

```bash
.venv/bin/python -m polystore.evaluate            # Sections 6-7: 10 questions x 7 trees x 2 runs -> results/eval.json (~2.1M tokens)
.venv/bin/python -m polystore.stats               # aggregate -> results/eval_stats.json (Tables 2-3)
.venv/bin/python -m polystore.count_keyword_filters   # "all 112 text filters are keyword matches"
.venv/bin/python -m polystore.final_eval          # Section 8: semantic leaves + baselines -> results/final_eval.json
.venv/bin/python -m polystore.final_eval --summary    # Table 4 from the logged results (no API calls, but .env must hold a key)
.venv/bin/python -m polystore.centralized_baseline   # Section 8: reviews copied into DuckDB, DIN-SQL only -> results/centralized_eval.json (no MongoDB needed)
.venv/bin/python -m polystore.bench2.evaluate     # Section 9, benchmark 2: hand tree A, A-sem, B-sem, one-shot, centralized x 2 runs -> results/bench2_eval.json (~1.1M tokens)
.venv/bin/python -m polystore.bench2.evaluate --summary   # benchmark 2 table from the logged results
./dbs.sh stop
```

Quick test of one question: `python -m polystore.evaluate --only Q1 --repeats 1`.
The full runs cost OpenAI tokens (gpt-4.1); on a 30k tokens/minute rate limit they take a few hours
because calls wait and retry. All numbers in the report can be checked without new API calls from the
logged results in `results/` (`eval.json`, `final_eval.json`, `centralized_eval.json`, `bench2_eval.json` hold every run: tree methods with a step-by-step trace of
NL sub-queries, generated SQL/MQL, rows, tokens and time; baselines with the generated queries and final answers).

### 5. Build the report

```bash
cd report && tectonic final_report.tex     # or upload final_report.tex to Overleaf
```

## Earlier stages

The sections below document the earlier stages: each translator run on its own (first data set),
the first two-tree prototype, and the Q3 benchmark.

## Data

| Database | Collection / table | Key |
| --- | --- | --- |
| MongoDB `shop` | `products`: name, color, tags, nested specs | PK `product_id` |
| DuckDB `data/shop.duckdb` | `ratings`: average_stars | PK `product_id` |
| DuckDB `data/shop.duckdb` | `reviews`: text, sentiment | PK `review_id`, FK `product_id` |

`reviews.product_id` and `ratings.product_id` logically reference MongoDB `products.product_id`.
DuckDB cannot enforce a key into another database, so this link is only by convention.

`data/` is generated storage; `init_data.py` rebuilds it.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then put your OpenAI key in .env
```

MongoDB must be installed (`brew install mongodb-community`). DuckDB needs no server.

## Run

```bash
./dbs.sh start                                   # start mongod
.venv/bin/python init_data.py                    # reset and load both databases
.venv/bin/python -m path1_dinsql.run_dinsql      # path 1
.venv/bin/python -m path2_text2mql.run_text2mql  # path 2
./dbs.sh stop
```

Each run prints every question's trace and writes details to `results/`.
Both paths use `OPENAI_MODEL` from `.env` (default `gpt-4.1`).

A DIN-SQL question uses about 8–10k tokens (its prompts carry many few-shot examples).
On a low OpenAI rate-limit tier (30k tokens/minute) calls get throttled; both paths
wait and retry automatically, so a run just takes longer.

## Path 1: DIN-SQL

`third_party/DIN-SQL/` is the unmodified upstream repo. Its `DIN-SQL.py` cannot run as is
(`API_KEY = #key` is not valid Python, it needs the pre-1.0 OpenAI SDK, and its
`requirements.txt` pins packages that do not install on current Python). So:

- `din_sql.py` loads only its prompts and helper functions.
- `run_dinsql.py` reproduces its per-question loop (schema linking → classification →
  EASY / NON-NESTED / NESTED generation → self-correction) with the current OpenAI SDK,
  using the same parameters. It then runs the generated SQL and the gold SQL on DuckDB and compares results.
- DIN-SQL expects the model to continue a prompt ending in `SELECT`. Current chat models
  return a full statement, often in a ```` ```sql ```` block with prose, so `extract_sql()`
  keeps only the SQL. Without this, every query fails to parse.
- `spider_schema.py` writes `tables.json` in Spider format: our DuckDB schema, plus Spider's
  `college_2` schema, which every DIN-SQL prompt includes for its few-shot examples.
- `dev.json`: questions with gold SQL.

## Path 2: Text-to-MQL

`run_text2mql.py` follows MongoDB's official example: a LangGraph ReAct agent with
`MongoDBDatabaseToolkit` and `MONGODB_AGENT_SYSTEM_PROMPT`. Besides the final text answer,
it records the MQL the agent executed and the raw result. `questions.json` holds the
questions and values expected in each result.

`third_party/langchain-mongodb/` is a reference copy; the code uses the pip package.

## NL2PolyStore: query execution trees

The setting from the problem definition: one DuckDB table `products(product_id, name, color, price)`
and one MongoDB collection `reviews {review_id, product_id, text}` with `reviews.product_id` → `products.product_id`
(separate databases from the ones above: `data/polystore.duckdb` and MongoDB `polystore`).

```bash
.venv/bin/python -m polystore.init_polystore     # load the data
.venv/bin/python -m polystore.run_trees          # run Tree A and Tree B, score against gold
```

- `translators.py`: both translators behind one contract (NL sub-query → native query + rows, or an error).
  The MQL agent's result cap (`top_k`, 5 in the official example) is raised so bound keys are not truncated.
- `tree.py`: Leaf, Binding (bind join: key values substituted into a leaf's NL) and Combine (join on the key).
- `run_trees.py`: one cross-engine question, two trees, hand-labelled gold answer.

### Q3: benchmark and evaluation

```bash
.venv/bin/python -m polystore.init_polystore     # 16 products, 30 hand-labelled reviews
.venv/bin/python -m polystore.evaluate           # 10 questions x 7 trees x 2 runs -> results/eval.json (~2M tokens)
.venv/bin/python -m polystore.stats              # aggregate numbers -> results/eval_stats.json
```

- `questions.py`: 10 SPJ questions; gold answers computed from the data and review labels.
- `hand_trees.py`: tree shapes A (bind MongoDB→DuckDB), B (independent), C (bind DuckDB→MongoDB), D (Compute).
- `tree.py`: adds the Compute node (inputs materialized in a scratch DuckDB, NL sent to DIN-SQL) and parallel leaves.
- `decomposer.py`: one LLM call returns up to 3 candidate trees from the two schemas.

## Earlier work

`archive/v1-ir-adapters/`: first demo (JSON IR with hand-written adapters over SQLite,
MongoDB and Redis), replaced by this design.
