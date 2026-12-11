"""Four hand-written tree shapes, instantiated for any question in questions.py.

A  bind join MongoDB -> DuckDB   reviews first, their product ids bound into the products sub-query
B  independent leaves            both sub-queries run in parallel, Combine joins on product_id
C  bind join DuckDB -> MongoDB   products first, their ids bound into the reviews sub-query
D  Compute                       DuckDB leaf + "all reviews" leaf; the review condition and the join
                                 are one new NL sub-query over both results (sent to DIN-SQL)
"""
from polystore.tree import Binding, Combine, Compute, Leaf

KEY = "product_id"
RET_P = "Return product_id, name, color and price."
RET_R = "Return review_id, product_id, stars and text for each."


def tree_a(q):
    reviews = Leaf("mongodb", f"Find the reviews that {q['doc_cond']}. {RET_R}")
    products = Leaf("duckdb", f"Which products with product_id in ({{values}}) {q['sql_cond']}? {RET_P}")
    return Combine(KEY, reviews, Binding(KEY, reviews, products))


def tree_b(q):
    reviews = Leaf("mongodb", f"Find the reviews that {q['doc_cond']}. {RET_R}")
    products = Leaf("duckdb", f"Which products {q['sql_cond']}? {RET_P}")
    return Combine(KEY, reviews, products)


def tree_c(q):
    products = Leaf("duckdb", f"Which products {q['sql_cond']}? {RET_P}")
    reviews = Leaf("mongodb", f"Find the reviews whose product_id is one of ({{values}}) and that {q['doc_cond']}. {RET_R}")
    return Combine(KEY, products, Binding(KEY, products, reviews))


def tree_d(q):
    products = Leaf("duckdb", f"Which products {q['sql_cond']}? {RET_P}")
    reviews = Leaf("mongodb", f"List every review. {RET_R}")
    nl = (f"Join products_result and reviews_result on product_id and keep only the reviews that "
          f"{q['doc_cond']}. Return product_id and review_id.")
    return Compute(nl, {"products_result": products, "reviews_result": reviews})


HAND_TREES = {"A": tree_a, "B": tree_b, "C": tree_c, "D": tree_d}
