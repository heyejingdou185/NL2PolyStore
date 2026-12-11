"""Validate an IR plan against the schema before anything is executed."""

TYPES = {"string": str, "number": (int, float)}
MERGE_STRATEGIES = {"intersect"}


class ValidationError(Exception):
    def __init__(self, errors):
        super().__init__("\n".join(errors))
        self.errors = errors


def locate_field(schema, field):
    """Return the name of the first source that holds the field, or None."""
    for name, src in schema["sources"].items():
        if field in src["fields"]:
            return name
    return None


def validate(ir, schema):
    """Return steps in execution order. Raise ValidationError listing every problem found."""
    steps = ir.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValidationError(["'steps' must be a non-empty list"])

    errors = []
    sources = schema["sources"]

    ids = [s.get("id") for s in steps]
    seen = set()
    dups = set()
    for i in ids:
        if i in seen:
            dups.add(i)
        seen.add(i)
    if dups:
        errors.append(f"duplicate step ids: {sorted(dups)}")

    for s in steps:
        sid = s.get("id")
        src_name = s.get("source")

        dep = s.get("depends_on")
        if dep is not None and dep not in ids:
            errors.append(f"{sid}: depends_on unknown step '{dep}'")

        src = sources.get(src_name)
        if src is None:
            errors.append(f"{sid}: unknown source '{src_name}' (allowed: {list(sources)})")
            continue

        cond = s.get("filter") or {}
        fname = cond.get("field")
        op = cond.get("op")
        value = cond.get("value")

        field = src["fields"].get(fname)
        if field is None:
            errors.append(f"{sid}: unknown field '{fname}' in {src_name} (allowed: {list(src['fields'])})")
            continue
        if op not in field["ops"]:
            errors.append(f"{sid}: op '{op}' not supported on {src_name}.{fname} (allowed: {field['ops']})")

        expected = TYPES[field["type"]]
        # bool is a subclass of int in Python, so reject it explicitly
        if isinstance(value, bool) or not isinstance(value, expected):
            errors.append(f"{sid}: value {value!r} is not a {field['type']} for {src_name}.{fname}")
        elif "values" in field and value not in field["values"]:
            errors.append(f"{sid}: value {value!r} not in {field['values']} for {src_name}.{fname}")

    merge = ir.get("merge", {})
    if merge.get("on") != schema["join_key"]:
        errors.append(f"merge.on must be '{schema['join_key']}'")
    if merge.get("strategy") not in MERGE_STRATEGIES:
        errors.append(f"merge.strategy must be one of {sorted(MERGE_STRATEGIES)}")

    for f in ir.get("output", []):
        if locate_field(schema, f) is None:
            errors.append(f"output: unknown field '{f}'")

    if errors:
        raise ValidationError(errors)
    return execution_order(steps)


def execution_order(steps):
    """Topologically sort steps by depends_on; reject cycles."""
    by_id = {s["id"]: s for s in steps}
    order = []
    done = set()

    def visit(sid, path):
        if sid in done:
            return
        if sid in path:
            cycle = " -> ".join(path + [sid])
            raise ValidationError([f"dependency cycle: {cycle}"])
        dep = by_id[sid].get("depends_on")
        if dep:
            visit(dep, path + [sid])
        done.add(sid)
        order.append(by_id[sid])

    for s in steps:
        visit(s["id"], [])
    return order
