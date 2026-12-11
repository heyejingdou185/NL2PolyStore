"""Query execution tree nodes and an executor.

Leaf     an NL sub-query sent to one engine's translator
Binding  takes key values from an executed node and substitutes them into a leaf's NL
Combine  joins two executed results on the key, no translation
Compute  a new NL sub-query over the full results of its inputs, sent to a translator
         (the inputs are materialized as tables in a scratch DuckDB; see translators.py)

A node referenced twice (e.g. a leaf feeding both a Binding and a Combine) runs once.
Independent children of a Combine / Compute run in parallel when they share no node and
use different translators (so each translator's token counter is only used by one thread).
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


@dataclass(eq=False)
class Leaf:
    engine: str
    nl: str


@dataclass(eq=False)
class Binding:
    key: str
    source: object
    target: Leaf  # its nl holds "{values}" where the bound key values go


@dataclass(eq=False)
class Combine:
    key: str
    left: object
    right: object


@dataclass(eq=False)
class Compute:
    nl: str
    inputs: dict = field(default_factory=dict)  # table name -> child node
    engine: str = "compute"


def children(node):
    if isinstance(node, Binding):
        return [node.source]
    if isinstance(node, Combine):
        return [node.left, node.right]
    if isinstance(node, Compute):
        return list(node.inputs.values())
    return []


def subtree(node):
    seen = {node}
    for c in children(node):
        seen |= subtree(c)
    return seen


def engines(node):
    out = set()
    for n in subtree(node):
        if isinstance(n, Leaf):
            out.add(n.engine)
        elif isinstance(n, Binding):
            out.add(n.target.engine)
        elif isinstance(n, Compute):
            out.add("compute")
    return out


def shape(node):
    """A short signature of the tree, e.g. Combine(Leaf[mongodb], Binding[mongodb->duckdb])."""
    if isinstance(node, Leaf):
        return f"Leaf[{node.engine}]"
    if isinstance(node, Binding):
        src = node.source.engine if isinstance(node.source, Leaf) else shape(node.source)
        return f"Binding[{src}->{node.target.engine}]"
    if isinstance(node, Combine):
        return f"Combine({shape(node.left)}, {shape(node.right)})"
    return "Compute(" + ", ".join(shape(c) for c in node.inputs.values()) + ")"


class LeafFailed(RuntimeError):
    pass


class Executor:
    def __init__(self, translators, parallel=True):
        self.translators = translators
        self.parallel = parallel
        self.done = {}   # node -> rows, so shared nodes run once
        self.trace = []  # one entry per executed step
        self.lock = threading.Lock()

    def run(self, node):
        if node in self.done:
            return self.done[node]
        if isinstance(node, Leaf):
            rows = self._leaf(node.engine, node.nl)
        elif isinstance(node, Binding):
            rows = self._binding(node)
        elif isinstance(node, Combine):
            left, right = self._children(node.left, node.right)
            rows = self._combine(node, left, right)
        else:
            rows = self._compute(node)
        self.done[node] = rows
        return rows

    def _children(self, a, b):
        independent = not (subtree(a) & subtree(b)) and not (engines(a) & engines(b))
        if self.parallel and independent:
            with ThreadPoolExecutor(2) as pool:
                fa, fb = pool.submit(self.run, a), pool.submit(self.run, b)
                return fa.result(), fb.result()
        return self.run(a), self.run(b)

    def _log(self, entry):
        with self.lock:
            self.trace.append(entry)

    def _call(self, engine, nl, **extra):
        start = time.time()
        try:
            out = self.translators[engine](nl, **extra)
        except Exception as e:  # rate limit, agent crash, ...: an explicit failure
            out = {"query": None, "rows": [], "error": f"{type(e).__name__}: {e}", "llm_calls": 0, "tokens": 0}
        self._log({"step": "leaf" if engine != "compute" else "compute", "engine": engine, "nl": nl,
                   "seconds": round(time.time() - start, 1), **out})
        if out["error"]:
            raise LeafFailed(f"{engine} failed: {out['error']}")
        return out["rows"]

    def _leaf(self, engine, nl):
        return self._call(engine, nl)

    def _binding(self, node):
        source_rows = self.run(node.source)
        values = sorted({str(row[node.key]) for row in source_rows if row.get(node.key) is not None})
        self._log({"step": "binding", "key": node.key, "values": values})
        if not values:
            return []
        bound = ", ".join(f"'{v}'" for v in values)
        return self._leaf(node.target.engine, node.target.nl.replace("{values}", bound))

    def _combine(self, node, left, right):
        joined = []
        for l in left:
            for r in right:
                if l.get(node.key) is not None and str(l.get(node.key)) == str(r.get(node.key)):
                    joined.append({**r, **l})
        self._log({"step": "combine", "key": node.key, "left": len(left), "right": len(right), "joined": len(joined)})
        return joined

    def _compute(self, node):
        items = list(node.inputs.items())
        if len(items) == 2:
            a, b = self._children(items[0][1], items[1][1])
            tables = {items[0][0]: a, items[1][0]: b}
        else:
            tables = {name: self.run(child) for name, child in items}
        return self._call("compute", node.nl, tables=tables)
