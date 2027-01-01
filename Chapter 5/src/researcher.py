"""
researcher.py
==============
Plan execution component for the Deep Search Agent.

Executes a ResearchPlan by running sub-tasks according to their
dependency graph. Independent tasks execute in parallel using
asyncio.gather(); dependent tasks wait for their prerequisites.

Uses PydanticAI Agent for LLM-based analysis tasks.
"""

import asyncio
from pydantic_ai import Agent

from common import (
    ResearchPlan,
    SubTask,
    TaskStatus,
    CompanyMetrics,
    synthesis_model,
    extract_ticker,
)
from tools.financial_data_fmp import get_financial_metrics #The free FMP version is used here to avoid the 429 error from the paid Financial Datasets API
from tools.sec_filings import get_risk_factors
from tools.web_search import search_financial_news

# PydanticAI agent for analysis tasks — replaces raw OpenAI API calls
analyst_agent = Agent(
    model=synthesis_model,
    system_prompt=(
        "You are a senior financial analyst. Analyze the provided data "
        "and produce a clear, factual response. Use specific numbers "
        "from the data. Do not fabricate data — if information is "
        "missing, state that explicitly."
    ),
    retries=1,
)


async def execute_plan(plan: ResearchPlan) -> dict[int, str]:
    """Execute a research plan, respecting task dependencies.

    Tasks with no unmet dependencies execute in parallel.
    Each wave of parallel tasks completes before the next
    wave of now-unblocked tasks begins.

    Args:
        plan: The ResearchPlan to execute.

    Returns:
        Mapping of task_id -> result string for all tasks.
    """
    results: dict[int, str] = {}
    tasks_by_id = {t.id: t for t in plan.sub_tasks}

    while any(t.status == TaskStatus.PENDING for t in plan.sub_tasks):
        # Find tasks whose dependencies are all completed
        ready = [
            t
            for t in plan.sub_tasks
            if t.status == TaskStatus.PENDING
            and all(
                tasks_by_id[dep].status == TaskStatus.COMPLETED
                for dep in t.dependencies
            )
        ]

        if not ready:
            # No tasks can proceed — either deadlock or all done
            pending = [
                t for t in plan.sub_tasks if t.status == TaskStatus.PENDING
            ]
            if pending:
                # Mark remaining as failed (unresolvable dependencies)
                for t in pending:
                    t.status = TaskStatus.FAILED
                    t.result = "Could not execute: unresolved dependencies"
                    results[t.id] = t.result
            break

        # Execute ready tasks in parallel
        async def _execute_one(task: SubTask) -> tuple[int, str]:
            task.status = TaskStatus.IN_PROGRESS
            try:
                result = await _route_and_execute(task, results)
                if not isinstance(result, str) or not result.strip():
                    raise ValueError("Task returned no evidence")
                task.status = TaskStatus.COMPLETED
                task.result = result
                return (task.id, result)
            except Exception as e:
                task.status = TaskStatus.FAILED
                error_msg = f"[FAILED] Task {task.id}: {str(e)}"
                task.result = error_msg
                return (task.id, error_msg)

        completed = await asyncio.gather(
            *[_execute_one(t) for t in ready]
        )

        for task_id, result in completed:
            results[task_id] = result
            status = tasks_by_id[task_id].status.value
            print(f"    [{status}] Task {task_id}: {tasks_by_id[task_id].description[:60]}")

    return results


async def _fetch_metrics_json(ticker: str) -> str:
    """Fetch financial metrics and serialize them as evidence text."""
    metrics = await get_financial_metrics(ticker)
    return metrics.model_dump_json(indent=2)


async def _route_and_execute(
    task: SubTask, prior_results: dict[int, str]
) -> str:
    """Route a sub-task to its data sources and execute it.

    Collects evidence from every requested data source in parallel, then:
    - single-source task: returns the raw tool output;
    - multi-source task: synthesizes all evidence (plus dependency
      context) with the LLM analyst;
    - no applicable tool (e.g., no ticker found): falls back to LLM
      analysis of prior results.

    Raises RuntimeError if every requested data source failed.
    """
    # Build context from dependency results
    context = ""
    if task.dependencies:
        dep_results = [
            prior_results[dep_id]
            for dep_id in task.dependencies
            if dep_id in prior_results
        ]
        context = "\n\n---\n\n".join(dep_results)

    sources = task.data_sources
    ticker = extract_ticker(task.description)

    # Collect evidence from every requested data source, in parallel
    calls = []
    if "financial_api" in sources and ticker:
        calls.append(("financial_api", _fetch_metrics_json(ticker)))
    if "sec_filing" in sources and ticker:
        calls.append(("sec_filing", get_risk_factors(ticker)))
    if "web_search" in sources:
        calls.append(("web_search", search_financial_news(task.description)))

    evidence = []
    errors = []
    if calls:
        results = await asyncio.gather(
            *(call for _, call in calls), return_exceptions=True
        )
        for (name, _), result in zip(calls, results):
            if isinstance(result, BaseException):
                errors.append(f"{name}: {result}")
            else:
                evidence.append((name, result))

    if not evidence:
        if errors:
            raise RuntimeError(
                f"All requested data sources failed for task {task.id}: "
                + "; ".join(errors)
            )
        # No tool applicable — pure analysis task
        return await _llm_analyze(task.description, context)

    if len(sources) == 1 and not errors:
        # Single-source task — return raw tool output
        return evidence[0][1]

    # Multi-source or partially failed task — synthesize with the analyst
    parts = [f"[{name}]\n{text}" for name, text in evidence]
    if errors:
        parts.append("[warnings]\n" + "\n".join(errors))
    if context:
        parts.append("[prior task results]\n" + context)
    return await _llm_analyze(task.description, "\n\n---\n\n".join(parts))


async def _llm_analyze(description: str, context: str) -> str:
    """Use a PydanticAI agent to analyze gathered data.

    Called for tasks that require reasoning rather than tool calls,
    such as comparative analysis or intermediate synthesis.

    Args:
        description: What the task should accomplish.
        context: Prior findings to reason about.

    Returns:
        LLM-generated analysis text.
    """
    prompt = (
        f"Task: {description}\n\n"
        f"Available data:\n{context if context else 'No prior data.'}"
    )

    result = await analyst_agent.run(prompt)
    return result.output
