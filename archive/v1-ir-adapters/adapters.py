"""Database adapters: translate one IR filter into a native query and return matching product_ids."""
import sqlite3
from pathlib import Path

import redis
from pymongo import MongoClient

DATA_DIR = Path(__file__).parent / "data"
SQLITE_PATH = DATA_DIR / "products.db"
MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "cp683"
REDIS_URL = "redis://localhost:6379/0"
RATINGS_KEY = "ratings"


class SQLiteAdapter:
    """Relational: table products(product_id, name, color)."""

    OPS = {"=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}

    def __init__(self):
        self.conn = sqlite3.connect(SQLITE_PATH)
        self.conn.row_factory = sqlite3.Row  # access columns by name

    def query(self, cond, ids=None):
        # field is whitelisted by the validator, so interpolating it is safe
        field = cond["field"]
        op = self.OPS[cond["op"]]
        sql = f"SELECT product_id FROM products WHERE {field} {op} ?"
        params = [cond["value"]]
        if ids is not None:
            placeholders = ", ".join("?" * len(ids))
            sql += f" AND product_id IN ({placeholders})"
            params += sorted(ids)

        rows = self.conn.execute(sql, params).fetchall()
        product_ids = {row["product_id"] for row in rows}
        shown = f"{sql}  params={params}"
        return shown, product_ids

    def fetch(self, ids, fields):
        columns = ", ".join(fields)
        placeholders = ", ".join("?" * len(ids))
        sql = f"SELECT product_id, {columns} FROM products WHERE product_id IN ({placeholders})"
        result = {}
        for row in self.conn.execute(sql, sorted(ids)):
            result[row["product_id"]] = {f: row[f] for f in fields}
        return result


class MongoAdapter:
    """Document: collection reviews, many documents per product."""

    OPS = {"=": "$eq", "!=": "$ne", ">": "$gt", ">=": "$gte", "<": "$lt", "<=": "$lte"}

    def __init__(self):
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        self.coll = client[MONGO_DB]["reviews"]

    def query(self, cond, ids=None):
        mongo_op = self.OPS[cond["op"]]
        q = {cond["field"]: {mongo_op: cond["value"]}}
        if ids is not None:
            q["product_id"] = {"$in": sorted(ids)}

        # distinct() gives existence semantics: a product matches if any review matches
        product_ids = set(self.coll.distinct("product_id", q))
        shown = f"reviews.distinct('product_id', {q})"
        return shown, product_ids

    def fetch(self, ids, fields):
        # many reviews per product, so each field collects a list of values
        result = {}
        for pid in ids:
            result[pid] = {f: [] for f in fields}

        for doc in self.coll.find({"product_id": {"$in": sorted(ids)}}):
            row = result[doc["product_id"]]
            for f in fields:
                row[f].append(doc.get(f))
        return result


class RedisAdapter:
    """Key-value: sorted set 'ratings', member = product_id, score = average_stars."""

    # op -> (min, max) score range; "(" marks an exclusive bound
    OPS = {
        "=": lambda v: (v, v),
        ">": lambda v: (f"({v}", "+inf"),
        ">=": lambda v: (v, "+inf"),
        "<": lambda v: ("-inf", f"({v}"),
        "<=": lambda v: ("-inf", v),
    }

    def __init__(self):
        self.r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

    def query(self, cond, ids=None):
        to_range = self.OPS[cond["op"]]
        lo, hi = to_range(cond["value"])
        members = set(self.r.zrangebyscore(RATINGS_KEY, lo, hi))
        cmd = f"ZRANGEBYSCORE {RATINGS_KEY} {lo} {hi}"
        if ids is not None:
            # Redis cannot filter by an id list here, so intersect client-side
            members &= ids
            cmd += f"  ∩ upstream {sorted(ids)}"
        return cmd, members

    def fetch(self, ids, fields):
        ids = sorted(ids)
        scores = self.r.zmscore(RATINGS_KEY, ids)
        result = {}
        for pid, score in zip(ids, scores):
            result[pid] = {"average_stars": score}
        return result


ENGINES = {"sqlite": SQLiteAdapter, "mongodb": MongoAdapter, "redis": RedisAdapter}


def check_schema(schema):
    """Fail fast if schema.json lists an op that the engine's adapter cannot run."""
    for name, src in schema["sources"].items():
        adapter_cls = ENGINES[src["engine"]]
        for fname, field in src["fields"].items():
            missing = set(field["ops"]) - set(adapter_cls.OPS)
            if missing:
                raise ValueError(
                    f"{name}.{fname}: schema lists {sorted(missing)}, "
                    f"but the {src['engine']} adapter does not support them"
                )


def connect(schema):
    """Create one adapter per source, keyed by source name."""
    check_schema(schema)
    adapters = {}
    for name, src in schema["sources"].items():
        adapter_cls = ENGINES[src["engine"]]
        adapters[name] = adapter_cls()
    return adapters
