"""LangGraph agent: text-to-SQL with verify+revise loop.

Graph shape:

    START -> attach_schema -> generate_sql -> execute -> verify
                                                          |
                                              ok=true ----+----> END
                                                          |
                                              ok=false ---+----> revise -> execute -> verify (loop)

Loop is capped at MAX_ITERATIONS total generate/revise calls.

The execute node and the graph wiring are provided. `generate_sql_node` is
filled in as a worked example; you implement `verify`, `revise`, and the
conditional router following the same shape.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

try:
    from langfuse import observe
except Exception:  # noqa: BLE001
    def observe(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator


from agent import prompts
from agent.execution import ExecutionResult, execute_sql
from agent.schema import render_schema

# Total generate + revise calls before the loop is forced to stop.
# 3-5 is a reasonable range; tune it as part of Phase 3.
MAX_ITERATIONS = 3

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507")
# vLLM ignores the key, but a hosted OpenAI-compatible provider needs a real one.
# Lets you point the agent at e.g. OpenAI while iterating without a running vLLM.
LLM_API_KEY = os.environ.get("OPENAI_API_KEY", "not-needed")


@dataclass
class AgentState:
    """State threaded through the graph. Extend with fields you need."""

    question: str
    db_id: str
    schema: str = ""
    sql: str = ""
    execution: ExecutionResult | None = None
    verify_ok: bool = False
    verify_issue: str = ""
    iteration: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


def llm() -> ChatOpenAI:
    """Chat client pointed at VLLM_BASE_URL (your local vLLM by default)."""
    return ChatOpenAI(
        model=VLLM_MODEL,
        base_url=VLLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=0.0,
    )


# ---- Nodes ------------------------------------------------------------

@observe(name="attach_schema")
def _attach_schema(state: AgentState) -> dict:
    """Provided. Render the DB schema once at the start of the run."""
    return {"schema": render_schema(state.db_id)}


def _extract_sql(text: str) -> str:
    """Pull a read-only SQL query out of an LLM reply."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text
    candidate = candidate.strip()

    # This assignment should execute read-only SQL only.
    # Ignore CREATE/INSERT/UPDATE/DELETE text copied from the schema or prose.
    match = re.search(r"\b(WITH|SELECT)\b", candidate, re.IGNORECASE)
    if not match:
        return "SELECT 1 WHERE 0;"

    candidate = candidate[match.start():]

    if ";" in candidate:
        candidate = candidate.split(";", 1)[0] + ";"

    return candidate.strip()


def _extract_json(text: str) -> dict[str, Any]:
    """Pull a small JSON object from an LLM reply.

    The verifier is instructed to return JSON, but small local models may wrap it
    in markdown or prose. This function tries to recover the first {...} block.
    """
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else text.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    return {
        "ok": False,
        "issue": f"Verifier did not return valid JSON: {text[:300]}",
    }


@observe(name="generate_sql")
def generate_sql_node(state: AgentState) -> dict:
    """Worked example - the other LLM nodes follow this same shape.

    Build messages from the prompts, call the shared llm(), extract the SQL,
    and return only the state fields you changed. `iteration` is bumped here
    (and in revise) so route_after_verify can enforce MAX_ITERATIONS.

    This node is wired and ready; fill in GENERATE_SQL_SYSTEM / GENERATE_SQL_USER
    in prompts.py to make it produce real queries.
    """
    response = llm().invoke([
        ("system", prompts.GENERATE_SQL_SYSTEM),
        ("user", prompts.GENERATE_SQL_USER.format(
            schema=state.schema,
            question=state.question,
        )),
    ])
    sql = _extract_sql(response.content)
    return {
        "sql": sql,
        "iteration": state.iteration + 1,
        "history": state.history + [{"node": "generate_sql", "sql": sql}],
    }


@observe(name="execute_sql")
def execute_node(state: AgentState) -> dict:
    """Provided. Runs the SQL and stores the result."""
    return {"execution": execute_sql(state.db_id, state.sql)}


@observe(name="verify")
def verify_node(state: AgentState) -> dict:
    """Decide whether state.execution plausibly answers state.question."""
    execution_text = state.execution.render() if state.execution is not None else "ERROR: no execution result"

    response = llm().invoke([
        ("system", prompts.VERIFY_SYSTEM),
        ("user", prompts.VERIFY_USER.format(
            question=state.question,
            schema=state.schema,
            sql=state.sql,
            execution=execution_text,
        )),
    ])

    parsed = _extract_json(response.content)
    ok = bool(parsed.get("ok", False))
    issue = str(parsed.get("issue", ""))

    if state.execution is not None and not state.execution.ok:
        ok = False
        issue = state.execution.error or issue or "SQL execution failed"

    question_lower = state.question.lower()
    sql_lower = state.sql.lower()

    if state.execution is not None and state.execution.ok:
        if state.execution.row_count == 0:
            ok = False
            issue = "SQL returned 0 rows, but the question likely expects data."

        if state.execution.rows:
            unique_rows = set(state.execution.rows)
            if len(unique_rows) < state.execution.row_count and "distinct" not in sql_lower:
                ok = False
                issue = "SQL returned duplicate rows. Use DISTINCT to return unique results."

        if "coordinate" in question_lower and not ("lat" in sql_lower and "lng" in sql_lower):
            ok = False
            issue = "Question asks for coordinates, but SQL does not select both lat and lng."

    return {
        "verify_ok": ok,
        "verify_issue": issue,
        "history": state.history + [{
            "node": "verify",
            "ok": ok,
            "issue": issue,
            "raw": response.content,
        }],
    }


@observe(name="revise")
def revise_node(state: AgentState) -> dict:
    """Produce a revised SQL query given the verifier issue and previous attempt."""
    execution_text = state.execution.render() if state.execution is not None else "ERROR: no execution result"

    response = llm().invoke([
        ("system", prompts.REVISE_SYSTEM),
        ("user", prompts.REVISE_USER.format(
            schema=state.schema,
            question=state.question,
            sql=state.sql,
            execution=execution_text,
            issue=state.verify_issue,
        )),
    ])

    sql = _extract_sql(response.content)
    return {
        "sql": sql,
        "iteration": state.iteration + 1,
        "history": state.history + [{"node": "revise", "sql": sql}],
    }


def route_after_verify(state: AgentState) -> str:
    """Return "revise" to loop, or "end" to terminate."""
    if state.verify_ok:
        return "end"
    if state.iteration >= MAX_ITERATIONS:
        return "end"
    return "revise"


# ---- Graph wiring -----------------------------------------------------

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("attach_schema", _attach_schema)
    g.add_node("generate_sql", generate_sql_node)
    g.add_node("execute", execute_node)
    g.add_node("verify", verify_node)
    g.add_node("revise", revise_node)

    g.add_edge(START, "attach_schema")
    g.add_edge("attach_schema", "generate_sql")
    g.add_edge("generate_sql", "execute")
    g.add_edge("execute", "verify")
    g.add_conditional_edges(
        "verify",
        route_after_verify,
        {"revise": "revise", "end": END},
    )
    g.add_edge("revise", "execute")
    return g.compile()


graph = build_graph()
