"""Benchmark 2 questions: SPJ over restaurants (DuckDB) x reviews (MongoDB), with gold answers.

Same format as polystore/questions.py: each question asks for (restaurant, review) pairs joined on
restaurant_id; sql_cond follows "Which restaurants ...", doc_cond follows "Find the reviews that ...".
Gold answers come from the data and the hand-written LABELS, not from a model.
"""
from polystore.bench2.data import LABELS, RESTAURANTS, REVIEWS

PRICE = {r[0]: r[4] for r in RESTAURANTS}
CUISINE = {r[0]: r[2] for r in RESTAURANTS}
AREA = {r[0]: r[3] for r in RESTAURANTS}
STARS = {r["review_id"]: r["stars"] for r in REVIEWS}


def _has(*labels):
    return lambda r: bool(LABELS[r] & set(labels))


QUESTIONS = [
    dict(id="Q1", question="Which downtown restaurants have a review that complains about slow service or a long wait?",
         sql_cond="are in the downtown neighborhood", doc_cond="complain about slow service or a long wait", semantic=True,
         p=lambda t: AREA[t] == "downtown", r=_has("wait-")),
    dict(id="Q2", question="Which restaurants with an average price under $20 have a 5-star review?",
         sql_cond="have a price less than 20", doc_cond="have 5 stars", semantic=False,
         p=lambda t: PRICE[t] < 20, r=lambda r: STARS[r] == 5),
    dict(id="Q3", question="Which Italian restaurants have a review that praises the food?",
         sql_cond="serve italian cuisine", doc_cond="praise the food", semantic=True,
         p=lambda t: CUISINE[t] == "italian", r=_has("food+")),
    dict(id="Q4", question="Which uptown restaurants have a review with 2 stars or fewer?",
         sql_cond="are in the uptown neighborhood", doc_cond="have 2 stars or fewer", semantic=False,
         p=lambda t: AREA[t] == "uptown", r=lambda r: STARS[r] <= 2),
    dict(id="Q5", question="Which restaurants with an average price over $35 have a review that complains about the price or value?",
         sql_cond="have a price greater than 35", doc_cond="complain about the price or poor value for money", semantic=True,
         p=lambda t: PRICE[t] > 35, r=_has("value-")),
    dict(id="Q6", question="Which restaurants with an average price under $25 have a review that complains about cleanliness?",
         sql_cond="have a price less than 25", doc_cond="complain about cleanliness or hygiene", semantic=True,
         p=lambda t: PRICE[t] < 25, r=_has("clean-")),
    dict(id="Q7", question="Which midtown restaurants have a review that complains about noise?",
         sql_cond="are in the midtown neighborhood", doc_cond="complain about noise", semantic=True,
         p=lambda t: AREA[t] == "midtown", r=_has("noise-")),
    dict(id="Q8", question="Which downtown or uptown restaurants have a review that complains about rude or bad service?",
         sql_cond="are in the downtown or uptown neighborhood", doc_cond="complain about rude or bad service from the staff", semantic=True,
         p=lambda t: AREA[t] in ("downtown", "uptown"), r=_has("service-")),
    dict(id="Q9", question="Which Japanese restaurants have a review that complains about small portions?",
         sql_cond="serve japanese cuisine", doc_cond="complain about small portions", semantic=True,
         p=lambda t: CUISINE[t] == "japanese", r=_has("portion-")),
    dict(id="Q10", question="Which restaurants with an average price under $30 have a review with at least 4 stars that praises the value for money?",
         sql_cond="have a price less than 30", doc_cond="have at least 4 stars and praise the value for money", semantic=True,
         p=lambda t: PRICE[t] < 30, r=lambda r: STARS[r] >= 4 and "value+" in LABELS[r]),
]

for q in QUESTIONS:
    q["gold"] = sorted((r["restaurant_id"], r["review_id"]) for r in REVIEWS
                       if q["p"](r["restaurant_id"]) and q["r"](r["review_id"]))


if __name__ == "__main__":
    for q in QUESTIONS:
        print(f"{q['id']:4} {'sem' if q['semantic'] else 'str'}  {q['gold']}")
