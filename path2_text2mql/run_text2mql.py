"""Path 2: natural language -> langchain-mongodb Text-to-MQL agent -> MongoDB.

Follows MongoDB's official example (ReAct agent + MongoDBDatabaseToolkit +
MONGODB_AGENT_SYSTEM_PROMPT). Besides the agent's final text answer, we keep the MQL
it actually executed and the raw result, which later steps need for merging.

Run from the project root:  python -m path2_text2mql.run_text2mql
"""
import json
import time
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langchain_mongodb.agent_toolkit import (
    MONGODB_AGENT_SYSTEM_PROMPT,
    MongoDBDatabase,
    MongoDBDatabaseToolkit,
)
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from config import MONGO_DB, MONGO_URI, OPENAI_MODEL, RESULTS_DIR, require_openai_key

HERE = Path(__file__).parent
QUESTIONS_JSON = HERE / "questions.json"


def build_agent(model, database=MONGO_DB, top_k=5):
    # max_retries: wait and retry when the account's tokens-per-minute limit is hit
    llm = ChatOpenAI(model=model, temperature=0, timeout=60, max_retries=8)
    db = MongoDBDatabase.from_connection_string(MONGO_URI, database=database)
    toolkit = MongoDBDatabaseToolkit(db=db, llm=llm)
    # top_k caps every result; the official example uses 5
    system_prompt = MONGODB_AGENT_SYSTEM_PROMPT.format(top_k=top_k)
    # the official example passes state_modifier=; current langgraph calls it prompt=
    return create_react_agent(llm, toolkit.get_tools(), prompt=system_prompt)


def summarize(messages):
    """Pull the tool calls, the last executed MQL and its raw result out of the agent's messages."""
    tool_calls = []
    outputs = {}
    llm_calls = 0
    tokens = 0
    for m in messages:
        if isinstance(m, AIMessage):
            llm_calls += 1
            if m.usage_metadata:
                tokens += m.usage_metadata["total_tokens"]
            for call in m.tool_calls:
                tool_calls.append(call)
        elif isinstance(m, ToolMessage):
            outputs[m.tool_call_id] = m.content

    steps = []
    mql, raw_result = None, None
    for call in tool_calls:
        steps.append(call["name"])
        if call["name"] == "mongodb_query":
            mql = call["args"]["query"]
            raw_result = outputs.get(call["id"])

    return {
        "tool_steps": steps,
        "mql": mql,
        "raw_result": raw_result,
        "answer": messages[-1].content,
        "llm_calls": llm_calls,
        "tokens": tokens,
    }


def main():
    require_openai_key()
    agent = build_agent(OPENAI_MODEL)
    questions = json.loads(QUESTIONS_JSON.read_text())
    records = []

    print(f"Text-to-MQL on MongoDB '{MONGO_DB}', model {OPENAI_MODEL}\n")
    for i, item in enumerate(questions, 1):
        start = time.time()
        state = agent.invoke({"messages": [("user", item["question"])]})
        record = {"question": item["question"], **summarize(state["messages"])}

        # lenient check: every expected value appears in the raw query result
        result_text = record["raw_result"] or ""
        record["expected"] = item["expected"]
        record["contains_expected"] = all(str(v) in result_text for v in item["expected"])
        record["seconds"] = round(time.time() - start, 1)
        records.append(record)

        print(f"[{i}] {item['question']}")
        print(f"    tools:  {' -> '.join(record['tool_steps'])}")
        print(f"    MQL:    {record['mql']}")
        print(f"    result: {record['raw_result']}")
        print(f"    answer: {record['answer']}")
        print(f"    expected {item['expected']} found: {record['contains_expected']}")
        print(f"    {record['llm_calls']} LLM calls, {record['tokens']} tokens, {record['seconds']}s\n")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "path2_text2mql.json"
    out.write_text(json.dumps(records, indent=2, default=str))
    found = sum(r["contains_expected"] for r in records)
    print(f"{found}/{len(records)} results contain the expected values. Details: {out.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
