"""Benchmark 2 (restaurants): a second domain for NL2PolyStore, with ordinary reviews.

T = restaurants(restaurant_id PK, name, cuisine, neighborhood, price)   DuckDB  data/bench2.duckdb
D = reviews {review_id, restaurant_id, stars, text}                    MongoDB database "bench2"
    d.restaurant_id = t.restaurant_id

Unlike benchmark 1, the reviews were not written to trap keyword matching: they are phrased the
way ordinary restaurant reviews are. LABELS holds hand-written topic + polarity labels for each
review (e.g. "wait-" = complains about slow service or a long wait). They are never stored in
MongoDB; bench2/questions.py uses them to compute gold answers.

Run from the project root:  python -m polystore.bench2.data
"""
import duckdb
from pymongo import MongoClient

from config import DATA_DIR, MONGO_URI

DUCKDB_PATH = DATA_DIR / "bench2.duckdb"
MONGO_DB = "bench2"
KEY = "restaurant_id"

# (restaurant_id, name, cuisine, neighborhood, average price per person in $)
RESTAURANTS = [
    ("A", "Luigi's Trattoria", "italian", "downtown", 28.0),
    ("B", "Sakura Sushi", "japanese", "downtown", 45.0),
    ("C", "Taco Loco", "mexican", "uptown", 15.0),
    ("D", "Golden Dragon", "chinese", "uptown", 22.0),
    ("E", "Le Petit Bistro", "french", "downtown", 65.0),
    ("F", "Curry House", "indian", "midtown", 20.0),
    ("G", "Burger Barn", "american", "midtown", 14.0),
    ("H", "Pho Saigon", "vietnamese", "uptown", 13.0),
    ("I", "Olive Grove", "greek", "midtown", 30.0),
    ("J", "Seoul BBQ", "korean", "downtown", 38.0),
    ("K", "Pasta Fresca", "italian", "uptown", 24.0),
    ("L", "The Steakhouse", "american", "downtown", 80.0),
    ("M", "Green Bowl", "vegetarian", "midtown", 18.0),
    ("N", "Ramen Ichiban", "japanese", "midtown", 16.0),
    ("O", "Casa Paella", "spanish", "downtown", 42.0),
    ("P", "Bangkok Garden", "thai", "uptown", 19.0),
]

# (review_id, restaurant_id, stars, text, labels)
# labels: food, service, wait, value, portion, clean, noise, ambience; + praise, - complaint
_REVIEWS = [
    ("R1", "A", 5, "The lasagna was rich and delicious, best Italian food in town.", {"food+"}),
    ("R2", "A", 3, "Good pasta, but we waited almost an hour for a table.", {"food+", "wait-"}),
    ("R3", "B", 5, "Fresh fish and beautifully made rolls. Worth every penny.", {"food+", "value+"}),
    ("R4", "B", 2, "Tiny portions for the price, I left hungry.", {"portion-", "value-"}),
    ("R5", "C", 4, "Cheap and tasty tacos, the salsa is great.", {"food+", "value+"}),
    ("R6", "C", 2, "The place was dirty and the tables were sticky.", {"clean-"}),
    ("R7", "D", 1, "Our waiter was rude and ignored us most of the night.", {"service-"}),
    ("R8", "D", 4, "Huge portions of dumplings, easily enough for two.", {"portion+"}),
    ("R9", "E", 5, "Excellent service, the staff made our anniversary special.", {"service+"}),
    ("R10", "E", 2, "Way too expensive for what you get.", {"value-"}),
    ("R11", "F", 5, "Amazing butter chicken and very friendly staff.", {"food+", "service+"}),
    ("R12", "F", 3, "Food was fine, but it is so loud you cannot hear each other.", {"noise-"}),
    ("R13", "G", 4, "Juicy burgers and quick service.", {"food+", "service+"}),
    ("R14", "G", 2, "Fries were cold and the burger was overcooked.", {"food-"}),
    ("R15", "H", 5, "A big bowl of pho for very little money.", {"value+", "portion+"}),
    ("R16", "H", 3, "Took forever to get our food even though it was half empty.", {"wait-"}),
    ("R17", "I", 4, "Lovely patio and a relaxed atmosphere.", {"ambience+"}),
    ("R18", "I", 2, "The lamb was dry and bland.", {"food-"}),
    ("R19", "J", 5, "Great meat quality and the staff grill it for you.", {"food+", "service+"}),
    ("R20", "J", 2, "Very noisy and smoky, my clothes smelled for days.", {"noise-", "ambience-"}),
    ("R21", "K", 1, "Found a hair in my pasta and the bathroom was filthy.", {"clean-", "food-"}),
    ("R22", "K", 4, "Homemade pasta at a fair price.", {"food+", "value+"}),
    ("R23", "L", 5, "Perfectly cooked steak, the best I have had.", {"food+"}),
    ("R24", "L", 2, "We waited 40 minutes between courses and the server never apologized.", {"wait-", "service-"}),
    ("R25", "M", 4, "Fresh, healthy bowls and lots of vegan options.", {"food+"}),
    ("R26", "M", 3, "Portions are small, I needed a snack afterwards.", {"portion-"}),
    ("R27", "N", 5, "Rich broth and perfectly chewy noodles.", {"food+"}),
    ("R28", "N", 2, "Long line out the door, we stood outside for 45 minutes.", {"wait-"}),
    ("R29", "O", 4, "Authentic paella and a warm, cozy room.", {"food+", "ambience+"}),
    ("R30", "O", 1, "The waiter got our order wrong twice and was annoyed when we asked.", {"service-"}),
    ("R31", "P", 5, "Spicy green curry exactly like in Thailand.", {"food+"}),
    ("R32", "P", 2, "The kitchen did not look clean and I got sick afterwards.", {"clean-"}),
]

REVIEWS = [{"review_id": r, "restaurant_id": t, "stars": s, "text": x} for r, t, s, x, _ in _REVIEWS]
LABELS = {r: labels for r, _, _, _, labels in _REVIEWS}

RESTAURANTS_DDL = ("CREATE TABLE restaurants (restaurant_id VARCHAR PRIMARY KEY, name VARCHAR, "
                   "cuisine VARCHAR, neighborhood VARCHAR, price DOUBLE)")


def init_duckdb(path=DUCKDB_PATH):
    DATA_DIR.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    with duckdb.connect(str(path)) as con:
        con.execute(RESTAURANTS_DDL)
        con.executemany("INSERT INTO restaurants VALUES (?, ?, ?, ?, ?)", RESTAURANTS)


def init_mongo():
    coll = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)[MONGO_DB]["reviews"]
    coll.drop()
    coll.insert_many([dict(r) for r in REVIEWS])


if __name__ == "__main__":
    init_duckdb()
    init_mongo()
    print(f"duckdb  restaurants: {len(RESTAURANTS)} rows ({DUCKDB_PATH.name})")
    print(f"mongodb {MONGO_DB}.reviews: {len(REVIEWS)} docs")
