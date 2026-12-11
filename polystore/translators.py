"""The translator contract: NL sub-query in, native query + typed rows (or an explicit failure) out.

Both translators stay black boxes: DIN-SQL for DuckDB, the langchain-mongodb Text-to-MQL
agent for MongoDB. Each call returns
    {"query": str | None, "rows": list[dict], "error": str | None, "llm_calls": int, "tokens": int}
"""
import json
from pathlib import Path

import duckdb

from config import DATA_DIR, OPENAI_MODEL, POLY_DUCKDB_PATH, POLY_MONGO_DB
from path1_dinsql.din_sql import load_din_sql, use_schema
from path1_dinsql.run_dinsql import LLM, din_sql
from path1_dinsql.spider_schema import write_tables_json
from path2_text2mql.run_text2mql import build_agent, summarize

TABLES_JSON = Path(__file__).parent / "tables.json"
DB_ID = "polystore"

# the official agent prompt caps results at top_k = 5, which would truncate bound keys
MQL_TOP_K = 1000


class SQLTranslator:
    def __init__(self):
        self.din = load_din_sql()
        write_tables_json(self.din, POLY_DUCKDB_PATH, TABLES_JSON, db_id=DB_ID)
        use_schema(self.din, TABLES_JSON)
        self.llm = LLM(OPENAI_MODEL)
        self.con = duckdb.connect(str(POLY_DUCKDB_PATH), read_only=True)

    def __call__(self, nl):
        calls, tokens = self.llm.calls, self.llm.tokens
        trace = din_sql(self.din, self.llm, nl, DB_ID)
        sql = trace["final_sql"]
        out = {"query": sql, "rows": [], "error": None}
        try:
            cursor = self.con.execute(sql)
            columns = [d[0] for d in cursor.description]
            out["rows"] = [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as e:
            out["error"] = f"SQL failed: {e}"
        out["llm_calls"] = self.llm.calls - calls
        out["tokens"] = self.llm.tokens - tokens
        return out


class MQLTranslator:
    def __init__(self):
        self.agent = build_agent(OPENAI_MODEL, database=POLY_MONGO_DB, top_k=MQL_TOP_K)

    def __call__(self, nl):
        state = self.agent.invoke({"messages": [("user", nl)]})
        summary = summarize(state["messages"])
        out = {"query": summary["mql"], "rows": [], "error": None,
               "llm_calls": summary["llm_calls"], "tokens": summary["tokens"]}
        if summary["mql"] is None:
            out["error"] = "agent ran no query"
            return out
        try:
            out["rows"] = json.loads(summary["raw_result"])
        except (TypeError, json.JSONDecodeError):
            out["error"] = f"query failed: {summary['raw_result']}"
        return out


COMPUTE_DUCKDB = DATA_DIR / "compute.duckdb"
COMPUTE_TABLES_JSON = Path(__file__).parent / "compute_tables.json"
SQL_TYPES = {bool: "BOOLEAN", int: "BIGINT", float: "DOUBLE", str: "VARCHAR"}


class ComputeTranslator:
    """Compute node: materialize the input results as tables in a scratch DuckDB, then send the
    NL sub-query to DIN-SQL (unmodified) with that scratch schema. No fixed merge rule."""

    def __init__(self):
        self.din = load_din_sql()
        self.llm = LLM(OPENAI_MODEL)

    def _materialize(self, tables):
        COMPUTE_DUCKDB.unlink(missing_ok=True)
        with duckdb.connect(str(COMPUTE_DUCKDB)) as con:
            for name, rows in tables.items():
                cols = {}
                for row in rows:
                    for k, v in row.items():
                        if type(v) in SQL_TYPES and k != "_id":
                            cols.setdefault(k, SQL_TYPES[type(v)])
                cols = cols or {"product_id": "VARCHAR"}
                con.execute(f"CREATE TABLE {name} (" + ", ".join(f'"{c}" {t}' for c, t in cols.items()) + ")")
                if rows:
                    con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(cols))})",
                                    [[row.get(c) if type(row.get(c)) in SQL_TYPES else None for c in cols]
                                     for row in rows])

    def __call__(self, nl, tables):
        self._materialize(tables)
        write_tables_json(self.din, COMPUTE_DUCKDB, COMPUTE_TABLES_JSON, db_id="compute")
        use_schema(self.din, COMPUTE_TABLES_JSON)
        calls, tokens = self.llm.calls, self.llm.tokens
        sql = din_sql(self.din, self.llm, nl, "compute")["final_sql"]
        out = {"query": sql, "rows": [], "error": None}
        try:
            with duckdb.connect(str(COMPUTE_DUCKDB), read_only=True) as con:
                cursor = con.execute(sql)
                columns = [d[0] for d in cursor.description]
                out["rows"] = [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as e:
            out["error"] = f"SQL failed: {e}"
        out["llm_calls"] = self.llm.calls - calls
        out["tokens"] = self.llm.tokens - tokens
        return out


def make_translators():
    return {"duckdb": SQLTranslator(), "mongodb": MQLTranslator(), "compute": ComputeTranslator()}
