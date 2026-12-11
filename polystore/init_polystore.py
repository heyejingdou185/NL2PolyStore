"""Load the NL2PolyStore dataset: one DuckDB table T and one MongoDB collection D.

T = products(product_id PK, name, color, price)       DuckDB
D = reviews {review_id, product_id, stars, text}       MongoDB, d.product_id = t.product_id

LABELS holds hand-written semantic labels for each review (topic + polarity). They are never
stored in MongoDB; questions.py uses them to compute gold answers.

Run from the project root:  python -m polystore.init_polystore
"""
import duckdb
from pymongo import MongoClient

from config import DATA_DIR, MONGO_URI, POLY_DUCKDB_PATH, POLY_MONGO_DB

PRODUCTS = [
    ("A", "Headphones", "blue", 79.0),
    ("B", "Speaker", "blue", 129.0),
    ("C", "Keyboard", "black", 59.0),
    ("D", "Mouse", "blue", 25.0),
    ("E", "Earbuds", "white", 49.0),
    ("F", "Smartwatch", "black", 199.0),
    ("G", "Tablet", "silver", 329.0),
    ("H", "Phone case", "red", 19.0),
    ("I", "Power bank", "black", 39.0),
    ("J", "Webcam", "white", 69.0),
    ("K", "Soundbar", "black", 249.0),
    ("L", "Fitness band", "red", 45.0),
    ("M", "Laptop stand", "silver", 35.0),
    ("N", "Gaming headset", "red", 89.0),
    ("O", "E-reader", "white", 139.0),
    ("P", "Charger", "blue", 29.0),
]

# (review_id, product_id, stars, text, labels)
# labels: topic + polarity, e.g. "battery-" = complains about battery life, "sound+" = praises sound
_REVIEWS = [
    ("R1", "A", 3, "Great sound, but the battery dies after a few hours.", {"battery-", "sound+"}),
    ("R2", "A", 5, "Very comfortable to wear all day.", {"comfort+"}),
    ("R3", "B", 5, "The battery lasts the whole weekend.", {"battery+"}),
    ("R4", "C", 2, "Keys feel cheap and rattle.", {"build-"}),
    ("R5", "D", 2, "Battery drains far too fast.", {"battery-"}),
    ("R6", "E", 1, "The battery died within a week.", {"battery-"}),
    ("R7", "E", 4, "Tiny and light, I forget they are in my ears.", {"comfort+"}),
    ("R8", "F", 2, "Charging it every night is annoying; it never makes it to the evening.", {"battery-"}),
    ("R9", "F", 5, "Screen is sharp and the strap feels solid.", {"build+"}),
    ("R10", "G", 1, "Arrived with a cracked corner, the packaging was useless.", {"shipping-"}),
    ("R11", "G", 5, "Fast, and the screen is gorgeous.", {"screen+"}),
    ("R12", "H", 1, "Cheap plastic, it snapped after two weeks.", {"build-"}),
    ("R13", "I", 5, "Charges my phone twice; no complaints about the battery at all.", {"battery+"}),
    ("R14", "I", 3, "Heavier than I expected.", {"weight-"}),
    ("R15", "J", 2, "Picture is grainy in low light.", {"picture-"}),
    ("R16", "J", 2, "Shipping took three weeks.", {"shipping-"}),
    ("R17", "K", 5, "Deep bass and crystal clear dialogue.", {"sound+"}),
    ("R18", "K", 2, "The sound is muddy unless you turn it way up.", {"sound-"}),
    ("R19", "L", 5, "Battery life is fantastic, a full week per charge.", {"battery+"}),
    ("R20", "L", 1, "The band gave me a rash after a day.", {"comfort-"}),
    ("R21", "M", 5, "Sturdy aluminium, does not wobble.", {"build+"}),
    ("R22", "N", 2, "Ear cups get hot and press on my glasses.", {"comfort-"}),
    ("R23", "N", 5, "Mic is clear and the sound is immersive.", {"sound+"}),
    ("R24", "O", 2, "Battery barely lasts a day of reading.", {"battery-"}),
    ("R25", "O", 5, "The screen is easy on the eyes.", {"screen+"}),
    ("R26", "P", 1, "Stopped working after a month, the cable frayed.", {"build-"}),
    ("R27", "D", 5, "Clicks are crisp and it fits my hand well.", {"comfort+"}),
    ("R28", "B", 3, "Sounds tinny at high volume.", {"sound-"}),
    ("R29", "C", 5, "Typing feels great and the build is solid.", {"build+"}),
    ("R30", "P", 2, "Package arrived late and the box was crushed.", {"shipping-"}),
]

REVIEWS = [{"review_id": r, "product_id": p, "stars": s, "text": t} for r, p, s, t, _ in _REVIEWS]
LABELS = {r: labels for r, _, _, _, labels in _REVIEWS}


def init_duckdb():
    DATA_DIR.mkdir(exist_ok=True)
    POLY_DUCKDB_PATH.unlink(missing_ok=True)
    with duckdb.connect(str(POLY_DUCKDB_PATH)) as con:
        con.execute("CREATE TABLE products (product_id VARCHAR PRIMARY KEY, name VARCHAR, color VARCHAR, price DOUBLE)")
        con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)


def init_mongo():
    coll = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)[POLY_MONGO_DB]["reviews"]
    coll.drop()
    coll.insert_many([dict(r) for r in REVIEWS])  # copy: insert_many adds _id in place


if __name__ == "__main__":
    init_duckdb()
    init_mongo()
    print(f"duckdb  products: {len(PRODUCTS)} rows ({POLY_DUCKDB_PATH.name})")
    print(f"mongodb {POLY_MONGO_DB}.reviews: {len(REVIEWS)} docs")
