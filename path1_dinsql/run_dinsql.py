"""Path 1: natural language -> DIN-SQL -> SQL -> DuckDB.

Follows the per-question loop of DIN-SQL.py's __main__ (schema linking, classification,
class-specific generation, self-correction), with the pre-1.0 OpenAI calls replaced
by the current SDK. Generated and gold SQL are both executed on DuckDB and compared.

Run from the project root:  python -m path1_dinsql.run_dinsql
"""
import json
import time
from pathlib import Path

import duckdb
from openai import OpenAI

from config import DUCKDB_PATH, OPENAI_MODEL, RESULTS_DIR, require_openai_key
from path1_dinsql.din_sql import load_din_sql, use_schema
from path1_dinsql.spider_schema import write_tables_json

HERE = Path(__file__).parent
TABLES_JSON = HERE / "tables.json"
DEV_JSON = HERE / "dev.json"


class LLM:
    """Same parameters as DIN-SQL's GPT4_generation / GPT4_debug."""

    def __init__(self, model):
        # the SDK waits and retries on rate limits; the original retried forever on any error
        self.client = OpenAI(max_retries=8)
        self.model = model
        self.calls = 0
        self.tokens = 0

    def _complete(self, prompt, max_tokens, stop):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
            top_p=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop,
        )
        self.calls += 1
        self.tokens += response.usage.total_tokens
        return response.choices[0].message.content

    def generation(self, prompt):
        return self._complete(prompt, max_tokens=600, stop=["Q:"])

    def debug(self, prompt):
        return self._complete(prompt, max_tokens=350, stop=["#", ";", "\n\n"])


def extract_sql(text):
    """Keep only the SQL from a model answer.

    DIN-SQL was written for 2023 GPT-4, which continued the prompt's trailing "SELECT".
    Current chat models answer with a full statement, often in a ```sql block followed by
    prose. Take the code block (or the first paragraph), and add "SELECT" only when the
    model continued the prompt instead of writing a full statement.
    """
    if "```" in text:
        text = text.split("```")[1].removeprefix("sql")
    text = text.strip().split("\n\n")[0]
    text = " ".join(text.split()).rstrip(";")
    if not text.upper().startswith(("SELECT", "WITH")):
        text = "SELECT " + text
    return text


def din_sql(din, llm, question, db_id):
    """One question through DIN-SQL's four modules. Returns a trace of every stage."""
    trace = {}

    # 1. schema linking
    raw = llm.generation(din.schema_linking_prompt_maker(question, db_id))
    try:
        schema_links = raw.split("Schema_links: ")[1]
    except IndexError:
        schema_links = "[]"
    schema_links = schema_links.strip().rstrip("*").strip()  # chat models add markdown bold
    trace["schema_links"] = schema_links

    # 2. classification; the original passes schema_links[1:] here
    classification = llm.generation(din.classification_prompt_maker(question, db_id, schema_links[1:]))
    try:
        predicted_class = classification.split("Label: ")[1]
    except IndexError:
        predicted_class = '"NESTED"'

    # 3. class-specific generation
    if '"EASY"' in predicted_class:
        trace["class"] = "EASY"
        sql = llm.generation(din.easy_prompt_maker(question, db_id, schema_links))
    elif '"NON-NESTED"' in predicted_class:
        trace["class"] = "NON-NESTED"
        raw = llm.generation(din.medium_prompt_maker(question, db_id, schema_links))
        sql = raw.split("SQL: ")[1] if "SQL: " in raw else "SELECT"
    else:
        trace["class"] = "NESTED"
        try:
            sub_questions = classification.split('questions = ["')[1].split('"]')[0]
        except IndexError:
            sub_questions = ""
        trace["sub_questions"] = sub_questions
        raw = llm.generation(din.hard_prompt_maker(question, db_id, schema_links, sub_questions))
        sql = raw.split("SQL: ")[1] if "SQL: " in raw else "SELECT"
    sql = extract_sql(sql)
    trace["generated_sql"] = sql

    # 4. self-correction; the original prepends "SELECT" to the answer, extract_sql handles both cases
    debugged = llm.debug(din.debuger(question, db_id, sql))
    trace["final_sql"] = extract_sql(debugged)
    return trace


def execute(con, sql):
    """Return (rows, error). Rows are sorted so results compare regardless of order."""
    try:
        rows = con.execute(sql).fetchall()
    except Exception as e:
        return None, str(e)
    return sorted(rows, key=str), None


def main():
    require_openai_key()
    din = load_din_sql()
    write_tables_json(din, DUCKDB_PATH, TABLES_JSON)
    use_schema(din, TABLES_JSON)

    llm = LLM(OPENAI_MODEL)
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    questions = json.loads(DEV_JSON.read_text())
    records = []

    print(f"DIN-SQL on DuckDB, model {OPENAI_MODEL}\n")
    for i, item in enumerate(questions, 1):
        calls_before = llm.calls
        tokens_before = llm.tokens
        start = time.time()
        trace = din_sql(din, llm, item["question"], item["db_id"])

        rows, error = execute(con, trace["final_sql"])
        gold_rows, _ = execute(con, item["query"])
        record = {
            "question": item["question"],
            **trace,
            "result": rows,
            "error": error,
            "gold_sql": item["query"],
            "gold_result": gold_rows,
            "match": rows == gold_rows,
            "llm_calls": llm.calls - calls_before,
            "tokens": llm.tokens - tokens_before,
            "seconds": round(time.time() - start, 1),
        }
        records.append(record)

        print(f"[{i}] {item['question']}")
        print(f"    class:  {record['class']}   schema links: {record['schema_links']}")
        print(f"    SQL:    {record['final_sql']}")
        print(f"    result: {error or rows}")
        print(f"    gold:   {gold_rows}   match: {record['match']}")
        print(f"    {record['llm_calls']} LLM calls, {record['tokens']} tokens, {record['seconds']}s\n")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "path1_dinsql.json"
    out.write_text(json.dumps(records, indent=2, default=str))
    matched = sum(r["match"] for r in records)
    print(f"{matched}/{len(records)} match the gold result. Details: {out.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
