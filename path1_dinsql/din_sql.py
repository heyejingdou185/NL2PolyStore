"""Load DIN-SQL's prompts and prompt builders from the unmodified upstream file.

DIN-SQL.py cannot be imported directly: it parses sys.argv at import time, has a
placeholder `API_KEY = #key` line that is not valid Python, and calls the pre-1.0
OpenAI SDK. We execute only the prompt section and the helper functions, and supply
the model calls ourselves.
"""
import types
from pathlib import Path

DIN_SQL_PATH = Path(__file__).parent.parent / "third_party" / "DIN-SQL" / "DIN-SQL.py"

PROMPTS_END = "#----------------------------------------------------------------------------------------------------------"
HELPERS_START = "def load_data(DATASET):"
MAIN_START = "if __name__ == '__main__':"


def load_din_sql():
    """Return a module holding DIN-SQL's prompts and *_prompt_maker / debuger / creatiing_schema."""
    source = DIN_SQL_PATH.read_text()
    prompts = source.split(PROMPTS_END)[0]
    helpers = HELPERS_START + source.split(HELPERS_START)[1].split(MAIN_START)[0]

    module = types.ModuleType("din_sql")
    exec(compile(prompts + "\n" + helpers, str(DIN_SQL_PATH), "exec"), module.__dict__)
    return module


def use_schema(din, tables_json_path):
    """Load a Spider-format tables.json into the globals DIN-SQL's helpers read."""
    schema, primary, foreign = din.creatiing_schema(str(tables_json_path))
    din.spider_schema = schema
    din.spider_primary = primary
    din.spider_foreign = foreign
