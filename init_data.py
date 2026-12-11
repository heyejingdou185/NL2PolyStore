"""Reset both databases and load the synthetic shop dataset.

MongoDB  shop.products : product documents, PK product_id
DuckDB   ratings       : one row per product, PK product_id
DuckDB   reviews       : PK review_id, FK product_id

reviews.product_id logically references MongoDB products.product_id. DuckDB cannot
enforce a key into another database, so inside DuckDB it references ratings instead.
"""
import duckdb
from pymongo import ASCENDING, MongoClient

from config import DATA_DIR, DUCKDB_PATH, MONGO_DB, MONGO_URI

PRODUCTS = [
    {"product_id": "A", "name": "Headphones", "color": "blue",
     "tags": ["wireless", "audio"], "specs": {"weight_g": 250, "battery_hours": 30}},
    {"product_id": "B", "name": "Speaker", "color": "blue",
     "tags": ["wireless", "audio"], "specs": {"weight_g": 900, "battery_hours": 12}},
    {"product_id": "C", "name": "Keyboard", "color": "black",
     "tags": ["wired", "office"], "specs": {"weight_g": 700}},
]
RATINGS = [("A", 4.5), ("B", 4.2), ("C", 4.8)]
REVIEWS = [
    ("R1", "A", "Great experience", "positive"),
    ("R2", "B", "Average experience", "neutral"),
    ("R3", "C", "Very satisfied", "positive"),
    ("R4", "A", "Battery could be better", "neutral"),
]


def init_mongo():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    coll = client[MONGO_DB]["products"]
    coll.drop()
    coll.create_index([("product_id", ASCENDING)], unique=True)
    coll.insert_many([dict(p) for p in PRODUCTS])  # copy: insert_many adds _id in place


def init_duckdb():
    DATA_DIR.mkdir(exist_ok=True)
    DUCKDB_PATH.unlink(missing_ok=True)
    with duckdb.connect(str(DUCKDB_PATH)) as con:
        con.execute("CREATE TABLE ratings (product_id VARCHAR PRIMARY KEY, average_stars DOUBLE)")
        con.execute("""
            CREATE TABLE reviews (
                review_id VARCHAR PRIMARY KEY,
                product_id VARCHAR REFERENCES ratings(product_id),
                text VARCHAR,
                sentiment VARCHAR
            )""")
        con.executemany("INSERT INTO ratings VALUES (?, ?)", RATINGS)
        con.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?)", REVIEWS)


if __name__ == "__main__":
    init_mongo()
    init_duckdb()
    print(f"mongodb {MONGO_DB}.products: {len(PRODUCTS)} docs")
    print(f"duckdb  ratings: {len(RATINGS)} rows, reviews: {len(REVIEWS)} rows ({DUCKDB_PATH.name})")
