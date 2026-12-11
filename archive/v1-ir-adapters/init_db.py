"""Reset all three databases and load the synthetic A/B/C dataset."""
import sqlite3

import redis
from pymongo import MongoClient

from adapters import DATA_DIR, MONGO_DB, MONGO_URI, RATINGS_KEY, REDIS_URL, SQLITE_PATH

PRODUCTS = [("A", "Headphones", "blue"), ("B", "Speaker", "blue"), ("C", "Keyboard", "black")]
REVIEWS = [
    {"review_id": "R1", "product_id": "A", "text": "Great experience", "sentiment": "positive"},
    {"review_id": "R2", "product_id": "B", "text": "Average experience", "sentiment": "neutral"},
    {"review_id": "R3", "product_id": "C", "text": "Very satisfied", "sentiment": "positive"},
]
RATINGS = {"A": 4.5, "B": 4.2, "C": 4.8}


def init_sqlite():
    DATA_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.execute("DROP TABLE IF EXISTS products")
        conn.execute("CREATE TABLE products (product_id TEXT PRIMARY KEY, name TEXT, color TEXT)")
        conn.executemany("INSERT INTO products VALUES (?, ?, ?)", PRODUCTS)


def init_mongo():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    coll = client[MONGO_DB]["reviews"]
    coll.drop()
    coll.insert_many([dict(r) for r in REVIEWS])  # copy: insert_many adds _id in place


def init_redis():
    r = redis.Redis.from_url(REDIS_URL)
    r.delete(RATINGS_KEY)
    r.zadd(RATINGS_KEY, RATINGS)


if __name__ == "__main__":
    init_sqlite()
    init_mongo()
    init_redis()
    print(f"sqlite  products: {len(PRODUCTS)} rows ({SQLITE_PATH.name})")
    print(f"mongodb reviews:  {len(REVIEWS)} docs ({MONGO_DB}.reviews)")
    print(f"redis   ratings:  {len(RATINGS)} members (key '{RATINGS_KEY}')")
