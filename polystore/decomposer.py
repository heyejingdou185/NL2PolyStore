"""LLM decomposer: question + both schemas -> up to K candidate execution trees.

One LLM call (temperature 0, JSON output). The model sees only the two schemas and the node
types; it is told nothing about which translator is better at what. Each candidate is a list of
named steps (a DAG, so a step can feed two parents); the last step is the answer.
"""
import json

from openai import OpenAI

from config import OPENAI_MODEL
from polystore.tree import Binding, Combine, Compute, Leaf

SYSTEM = """You plan cross-database queries. Two databases, each with its own natural-language-to-query translator:

- "duckdb" (relational, NL -> SQL): table products(product_id TEXT PRIMARY KEY, name TEXT, color TEXT, price DOUBLE)
- "mongodb" (document, NL -> MQL): collection reviews {review_id, product_id, stars (int 1-5), text}
  reviews.product_id references products.product_id

A translator only sees its own database. You never write SQL or MQL; you write natural-language sub-queries.
A plan is a list of steps. Step types:
  {"id": "s1", "op": "leaf", "engine": "duckdb"|"mongodb", "nl": "<sub-query>"}
  {"id": "s2", "op": "bind", "source": "<step id>", "key": "product_id", "engine": "duckdb"|"mongodb",
   "nl": "<sub-query containing the literal placeholder {values}>"}
      runs the sub-query after replacing {values} with the key values from the source step's result
  {"id": "s3", "op": "combine", "left": "<step id>", "right": "<step id>", "key": "product_id"}
      joins two results on the key (fixed rule, no translator)
  {"id": "s4", "op": "compute", "inputs": {"<table name>": "<step id>", ...}, "nl": "<sub-query>"}
      loads each input result as a table and sends the sub-query to the SQL translator over those tables
The last step's result is the answer and must contain product_id and review_id for each matching pair.
Every sub-query must say which columns to return (always include product_id; include review_id for reviews).
A step may be used by more than one later step."""

USER = """Question: {question}

Give up to {k} structurally different candidate plans, best first.
Answer as JSON: {{"candidates": [{{"rationale": "<one sentence>", "steps": [...]}}, ...]}}"""


class PlanError(ValueError):
    pass


def build(steps):
    """Turn a list of step dicts into tree nodes. Raises PlanError on any malformed step."""
    nodes = {}

    def ref(sid):
        if sid not in nodes:
            raise PlanError(f"unknown step {sid!r}")
        return nodes[sid]

    for s in steps:
        op, sid = s.get("op"), s.get("id")
        if op == "leaf":
            if s.get("engine") not in ("duckdb", "mongodb"):
                raise PlanError(f"bad engine {s.get('engine')!r}")
            nodes[sid] = Leaf(s["engine"], s["nl"])
        elif op == "bind":
            if "{values}" not in s.get("nl", "") or s.get("engine") not in ("duckdb", "mongodb"):
                raise PlanError(f"bad bind step {sid}")
            nodes[sid] = Binding(s.get("key", "product_id"), ref(s["source"]), Leaf(s["engine"], s["nl"]))
        elif op == "combine":
            nodes[sid] = Combine(s.get("key", "product_id"), ref(s["left"]), ref(s["right"]))
        elif op == "compute":
            inputs = {name: ref(v) for name, v in s.get("inputs", {}).items()}
            if not inputs or not all(n.isidentifier() for n in inputs):
                raise PlanError(f"bad compute inputs in {sid}")
            nodes[sid] = Compute(s["nl"], inputs)
        else:
            raise PlanError(f"unknown op {op!r}")
    if not steps:
        raise PlanError("empty plan")
    return nodes[steps[-1]["id"]]


class Decomposer:
    def __init__(self, model=OPENAI_MODEL, k=3):
        self.client = OpenAI(max_retries=8)
        self.model, self.k = model, k

    def __call__(self, question):
        response = self.client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": USER.format(question=question, k=self.k)}])
        raw = json.loads(response.choices[0].message.content)
        candidates = []
        for i, c in enumerate(raw.get("candidates", [])[: self.k]):
            try:
                tree, error = build(c.get("steps", [])), None
            except (PlanError, KeyError, TypeError) as e:
                tree, error = None, f"{type(e).__name__}: {e}"
            candidates.append({"rank": i + 1, "rationale": c.get("rationale"), "steps": c.get("steps"),
                               "tree": tree, "error": error})
        return candidates, {"llm_calls": 1, "tokens": response.usage.total_tokens}
