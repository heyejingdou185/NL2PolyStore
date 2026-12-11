"""Write a Spider-format tables.json that DIN-SQL can read.

It holds two databases:
- college_2: the Spider schema DIN-SQL's few-shot examples are written against. Every
  prompt includes it, so it must be present. Rebuilt from DIN-SQL's own prompt text.
- shop: read from our DuckDB file (tables, columns, primary and foreign keys).
"""
import json
import re

import duckdb

SPIDER_TYPES = {"VARCHAR": "text", "DOUBLE": "number", "INTEGER": "number", "BIGINT": "number"}


def build_entry(db_id, tables, primary_keys, foreign_keys):
    """tables: {name: [(column, spider_type)]}; keys given as (table, column) pairs."""
    column_names = [[-1, "*"]]
    column_types = ["text"]
    index = {}
    for t_idx, (table, columns) in enumerate(tables.items()):
        for column, col_type in columns:
            index[(table, column)] = len(column_names)
            column_names.append([t_idx, column])
            column_types.append(col_type)

    pks = []
    for key in primary_keys:
        pks.append(index[key])
    fks = []
    for src, dst in foreign_keys:
        fks.append([index[src], index[dst]])

    return {
        "db_id": db_id,
        "table_names_original": list(tables),
        "table_names": list(tables),
        "column_names_original": column_names,
        "column_names": column_names,
        "column_types": column_types,
        "primary_keys": pks,
        "foreign_keys": fks,
    }


def college_2_entry(din):
    """Rebuild college_2 from the first example of DIN-SQL's schema linking prompt."""
    block = din.schema_linking_prompt.split("Q:")[0]
    tables = {}
    for name, cols in re.findall(r"Table (\w+), columns = \[\*,([^\]]*)\]", block):
        tables[name] = [(c, "text") for c in cols.split(",")]

    fk_text = re.search(r"Foreign_keys = \[(.*)\]", block).group(1)
    foreign_keys = []
    for pair in fk_text.split(","):
        left, right = pair.split(" = ")
        foreign_keys.append((tuple(left.split(".")), tuple(right.split("."))))
    return build_entry("college_2", tables, [], foreign_keys)


def duckdb_entry(db_id, duckdb_path):
    with duckdb.connect(str(duckdb_path), read_only=True) as con:
        tables = {}
        rows = con.execute("""
            SELECT table_name, column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'main' ORDER BY table_name, ordinal_position""").fetchall()
        for table, column, data_type in rows:
            tables.setdefault(table, []).append((column, SPIDER_TYPES.get(data_type, "text")))

        primary_keys, foreign_keys = [], []
        constraints = con.execute("""
            SELECT table_name, constraint_type, constraint_column_names,
                   referenced_table, referenced_column_names
            FROM duckdb_constraints() WHERE constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')""").fetchall()
        for table, kind, columns, ref_table, ref_columns in constraints:
            if kind == "PRIMARY KEY":
                primary_keys.append((table, columns[0]))
            else:
                foreign_keys.append(((table, columns[0]), (ref_table, ref_columns[0])))

    return build_entry(db_id, tables, primary_keys, foreign_keys)


def write_tables_json(din, duckdb_path, out_path, db_id="shop"):
    entries = [college_2_entry(din), duckdb_entry(db_id, duckdb_path)]
    out_path.write_text(json.dumps(entries, indent=2))
