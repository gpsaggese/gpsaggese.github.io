"""
Run a LangGraph agent on one (task, error kind, seed) and print the run record
as JSON.

The agent is an explicit graph with two nodes: `agent` (the model decides the
next step) and `tools` (runs the Python code it wrote), looping until the
model answers without calling a tool. It uses the same model, prompt and
`run_python` tool as the AutoGen single agent.

> python run_langgraph.py --task heart --error_kind clean --seed 42 --run_dir results/runs/heart/clean/langgraph
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents_utils as dsautils  # noqa: E402

SYSTEM_MESSAGE = """You are an expert data scientist.
Solve the task by writing Python code and running it with the run_python tool.
Each tool call runs a separate script, so load the data from the files in every
script. When predictions.csv and report.md are written, reply with a short
summary and stop calling tools."""

# At most this many model -> tool rounds (each round is two graph steps).
MAX_TOOL_ROUNDS = 15
# The model sees the task plus its last few messages.
CONTEXT_TAIL_SIZE = 6
# Retries when the provider rejects a badly formatted tool call.
TOOL_CALL_RETRIES = 4


def _is_tool_call_format_error(error: BaseException) -> bool:
    text = str(error).lower()
    return ("tool call" in text and ("parse" in text or "json" in text)) or "tool_use_failed" in text


def _trim(messages: List[Any]) -> List[Any]:
    """
    Keep the task message and the last few messages.

    The kept tail never starts with a tool result, whose tool call would be
    missing.
    """
    from langchain_core.messages import ToolMessage

    if len(messages) <= CONTEXT_TAIL_SIZE + 1:
        return messages
    tail = messages[-CONTEXT_TAIL_SIZE:]
    while tail and isinstance(tail[0], ToolMessage):
        tail = tail[1:]
    return [messages[0]] + tail


def build_graph(run_dir: str, make_model, pool: dsautils.KeyPool, usage: Dict[str, int]):
    """
    Build the agent graph.

    :param run_dir: run directory with the data files
    :param make_model: function `api_key -> chat model with tools bound`
    :param pool: API keys to rotate through on rate limits
    :param usage: dict updated with prompt / completion tokens
    :return: compiled graph
    """
    from langchain_core.messages import SystemMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    runner = dsautils.make_python_runner(run_dir)

    @tool
    def run_python(code: str) -> str:
        """Run a Python script in the working directory and return its output."""
        return runner(code)

    tools = [run_python]
    state = {"model": make_model(pool.current, tools), "format_retries": 0}

    def agent(graph_state: MessagesState) -> Dict[str, Any]:
        rate_limits = 0
        while True:
            try:
                messages = [SystemMessage(SYSTEM_MESSAGE)] + _trim(graph_state["messages"])
                reply = state["model"].invoke(messages)
                pool.on_success()
                meta = getattr(reply, "usage_metadata", None) or {}
                usage["prompt"] += meta.get("input_tokens", 0) or 0
                usage["completion"] += meta.get("output_tokens", 0) or 0
                return {"messages": [reply]}
            except Exception as e:  # pylint: disable=broad-except
                if _is_tool_call_format_error(e) and state["format_retries"] < TOOL_CALL_RETRIES:
                    state["format_retries"] += 1
                    continue
                if dsautils.is_rate_limit_error(e) and rate_limits < dsautils.MAX_RATE_LIMIT_EVENTS:
                    rate_limits += 1
                    # Raises when every key is out of daily quota.
                    wait_s = pool.on_rate_limit(e)
                    state["model"] = make_model(pool.current, tools)
                    time.sleep(wait_s)
                    continue
                raise

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(), state


def make_groq_model(config: Dict[str, str]):
    """
    Return a function `api_key, tools -> chat model with tools bound`.
    """
    from langchain_openai import ChatOpenAI

    def make_model(api_key: str, tools: List[Any]):
        # Rate limits are handled by the agent node, which switches keys.
        model = ChatOpenAI(
            model=config["model"], base_url=config["base_url"], api_key=api_key, max_retries=1
        )
        return model.bind_tools(tools)

    return make_model


def run(task: str, error_kind: str, seed: int, run_dir: str, make_model=None, pool=None) -> Dict[str, Any]:
    """
    Run the LangGraph agent end to end and return the run record.

    :param make_model: model factory; built from the configured provider if None
    :param pool: key pool; built from the configured keys if None
    """
    from langchain_core.messages import HumanMessage

    os.makedirs(run_dir, exist_ok=True)
    inputs = dsautils.make_run_inputs(task, error_kind, seed=seed)
    paths = dsautils.save_agent_inputs(inputs, run_dir)
    prompt = dsautils.build_llm_prompt(inputs, paths)
    if make_model is None:
        make_model = make_groq_model(dsautils.get_llm_config())
    pool = pool or dsautils.make_key_pool(run_dir)
    usage = {"prompt": 0, "completion": 0}
    graph, state = build_graph(run_dir, make_model, pool, usage)
    notes = ""
    messages: List[Any] = []
    with dsautils.Timer() as t:
        try:
            final = graph.invoke(
                {"messages": [HumanMessage(prompt)]},
                config={"recursion_limit": 2 * MAX_TOOL_ROUNDS + 1},
            )
            messages = final["messages"]
        except Exception as e:  # pylint: disable=broad-except
            if dsautils.is_rate_limit_error(e):
                # Out of free quota: fail, so the grid retries this run later.
                raise
            notes = f"agent error: {type(e).__name__}: {e}"[:300]
    with open(os.path.join(run_dir, "transcript.md"), "w") as f:
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
            calls = getattr(msg, "tool_calls", None)
            if calls:
                content += "\n" + json.dumps(calls)[:3000]
            f.write(f"## {type(msg).__name__}\n\n{content[:4000]}\n\n")
    record = dsautils.finish_llm_run(
        inputs,
        "langgraph",
        run_dir,
        runtime_s=t.seconds,
        prompt_tokens=usage["prompt"],
        completion_tokens=usage["completion"],
        notes=notes,
    )
    record["n_messages"] = len(messages)
    record["n_code_steps"] = len(os.listdir(os.path.join(run_dir, "code")))
    record["tool_call_retries"] = state["format_retries"]
    record["key_switches"] = pool.switches
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--error_kind", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    record = run(args.task, args.error_kind, args.seed, args.run_dir)
    # Last line of stdout: the record, read by the utils.
    print(json.dumps(record, default=str))


if __name__ == "__main__":
    main()
