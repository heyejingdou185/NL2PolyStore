"""SPJ question set over products (DuckDB) x reviews (MongoDB), with gold answers.

Every question asks for (product, review) pairs joined on product_id. Each has:
  sql_cond  the condition on products, phrased to follow "Which products ..."
  doc_cond  the condition on reviews,  phrased to follow "Find the reviews that ..."
  semantic  True when doc_cond needs understanding of the review text (not just stars)
The gold answer is computed from the data and the hand-written review LABELS, not from any model.
"""
from polystore.init_polystore import LABELS, PRODUCTS, REVIEWS

PRICE = {p: price for p, _, _, price in PRODUCTS}
COLOR = {p: color for p, _, color, _ in PRODUCTS}
STARS = {r["review_id"]: r["stars"] for r in REVIEWS}


def _has(*labels):
    return lambda r: bool(LABELS[r] & set(labels))


QUESTIONS = [
    dict(id="Q1", question="Which blue products under $100 have a review that complains about battery life?",
         sql_cond="are blue and cost less than 100", doc_cond="complain about battery life", semantic=True,
         p=lambda p: COLOR[p] == "blue" and PRICE[p] < 100, r=_has("battery-")),
    dict(id="Q2", question="Which products that cost more than $100 have a 5-star review?",
         sql_cond="cost more than 100", doc_cond="have 5 stars", semantic=False,
         p=lambda p: PRICE[p] > 100, r=lambda r: STARS[r] == 5),
    dict(id="Q3", question="Which black products have a review that praises the sound?",
         sql_cond="are black", doc_cond="praise the sound quality", semantic=True,
         p=lambda p: COLOR[p] == "black", r=_has("sound+")),
    dict(id="Q4", question="Which products under $50 have a review with 2 stars or fewer?",
         sql_cond="cost less than 50", doc_cond="have 2 stars or fewer", semantic=False,
         p=lambda p: PRICE[p] < 50, r=lambda r: STARS[r] <= 2),
    dict(id="Q5", question="Which red products have a review that complains about comfort?",
         sql_cond="are red", doc_cond="complain that the product is uncomfortable to wear", semantic=True,
         p=lambda p: COLOR[p] == "red", r=_has("comfort-")),
    dict(id="Q6", question="Which products over $100 have a review that complains about battery life?",
         sql_cond="cost more than 100", doc_cond="complain about battery life", semantic=True,
         p=lambda p: PRICE[p] > 100, r=_has("battery-")),
    dict(id="Q7", question="Which products priced between $30 and $100 have a review that praises the battery life?",
         sql_cond="cost between 30 and 100", doc_cond="praise the battery life", semantic=True,
         p=lambda p: 30 <= PRICE[p] <= 100, r=_has("battery+")),
    dict(id="Q8", question="Which white or silver products have a review that reports a shipping or delivery problem?",
         sql_cond="are white or silver", doc_cond="report a shipping or delivery problem", semantic=True,
         p=lambda p: COLOR[p] in ("white", "silver"), r=_has("shipping-")),
    dict(id="Q9", question="Which products under $60 have a review that complains about build quality or durability?",
         sql_cond="cost less than 60", doc_cond="complain about build quality or durability", semantic=True,
         p=lambda p: PRICE[p] < 60, r=_has("build-")),
    dict(id="Q10", question="Which blue products have a review with at least 3 stars that talks about the sound?",
         sql_cond="are blue", doc_cond="have at least 3 stars and talk about the sound", semantic=True,
         p=lambda p: COLOR[p] == "blue", r=lambda r: STARS[r] >= 3 and bool(LABELS[r] & {"sound+", "sound-"})),
]

for q in QUESTIONS:
    q["gold"] = sorted((r["product_id"], r["review_id"]) for r in REVIEWS
                       if q["p"](r["product_id"]) and q["r"](r["review_id"]))


if __name__ == "__main__":
    for q in QUESTIONS:
        print(f"{q['id']:4} {'sem' if q['semantic'] else 'str'}  {q['gold']}")
