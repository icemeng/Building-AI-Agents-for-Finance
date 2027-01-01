"""
Tests for researcher.py task routing (_route_and_execute / execute_plan).

Run from the Chapter 5 directory:

    .venv/Scripts/python -m unittest discover -s tests -v

Tools and the LLM analyst are mocked; no network or API keys needed.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import AsyncMock

# Same import setup as the other test modules: src/common.py reads provider
# env vars at import time, so set dummies before importing researcher.
CHAPTER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CHAPTER_DIR / "src"

os.environ.setdefault("OPENAI_BASE_URL", "https://llm.invalid/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-llm-key")
os.environ.setdefault("FINANCIAL_DATASETS_API_KEY", "test-financial-key")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import researcher  # noqa: E402
from common import CompanyMetrics, ResearchPlan, SubTask, TaskStatus  # noqa: E402


def make_task(task_id=1, description="Fetch NVIDIA's latest quarter",
              sources=None, dependencies=None):
    return SubTask(
        id=task_id,
        description=description,
        data_sources=sources or ["financial_api"],
        dependencies=dependencies or [],
    )


class RouteAndExecuteTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_source_returns_raw_tool_output(self):
        task = make_task(sources=["financial_api"])
        metrics = CompanyMetrics(ticker="NVDA", revenue=100.0, eps=1.5)
        with mock.patch.object(
            researcher, "get_financial_metrics", new=AsyncMock(return_value=metrics)
        ), mock.patch.object(
            researcher, "_llm_analyze", new=AsyncMock()
        ) as llm:
            result = await researcher._route_and_execute(task, {})

        self.assertIn('"ticker": "NVDA"', result)
        llm.assert_not_called()

    async def test_mixed_sources_gather_all_then_synthesize(self):
        task = make_task(
            task_id=4,
            description="Assess NVIDIA's AI-chip competitive advantages",
            sources=["sec_filing", "web_search"],
            dependencies=[1],
        )
        with mock.patch.object(
            researcher, "get_risk_factors", new=AsyncMock(return_value="SEC risk text")
        ) as sec, mock.patch.object(
            researcher, "search_financial_news", new=AsyncMock(return_value="News text")
        ) as web, mock.patch.object(
            researcher, "_llm_analyze", new=AsyncMock(return_value="analysis")
        ) as llm:
            result = await researcher._route_and_execute(task, {1: "prior data"})

        self.assertEqual(result, "analysis")
        sec.assert_awaited_once_with("NVDA")
        web.assert_awaited_once()
        llm.assert_awaited_once()
        context = llm.await_args.args[1]
        self.assertIn("[sec_filing]\nSEC risk text", context)
        self.assertIn("[web_search]\nNews text", context)
        self.assertIn("prior data", context)

    async def test_all_sources_failed_raises_with_real_errors(self):
        task = make_task(
            description="Assess NVIDIA's risks",
            sources=["financial_api", "sec_filing"],
        )
        with mock.patch.object(
            researcher, "get_financial_metrics",
            new=AsyncMock(side_effect=RuntimeError("no credits")),
        ), mock.patch.object(
            researcher, "get_risk_factors",
            new=AsyncMock(side_effect=RuntimeError("no filing")),
        ):
            with self.assertRaises(RuntimeError) as cm:
                await researcher._route_and_execute(task, {})

        self.assertIn("no credits", str(cm.exception))
        self.assertIn("no filing", str(cm.exception))

    async def test_partial_failure_still_synthesizes_with_warning(self):
        task = make_task(
            description="Assess NVIDIA's risks",
            sources=["sec_filing", "web_search"],
        )
        with mock.patch.object(
            researcher, "get_risk_factors",
            new=AsyncMock(side_effect=RuntimeError("edgar down")),
        ), mock.patch.object(
            researcher, "search_financial_news", new=AsyncMock(return_value="News text")
        ), mock.patch.object(
            researcher, "_llm_analyze", new=AsyncMock(return_value="analysis")
        ) as llm:
            result = await researcher._route_and_execute(task, {})

        self.assertEqual(result, "analysis")
        context = llm.await_args.args[1]
        self.assertIn("[warnings]", context)
        self.assertIn("edgar down", context)
        self.assertIn("News text", context)

    async def test_no_applicable_tool_falls_back_to_llm(self):
        task = make_task(
            description="Assess overall market trends",
            sources=["financial_api"],
        )
        with mock.patch.object(
            researcher, "get_financial_metrics", new=AsyncMock()
        ) as fetch, mock.patch.object(
            researcher, "_llm_analyze", new=AsyncMock(return_value="analysis")
        ):
            result = await researcher._route_and_execute(task, {})

        self.assertEqual(result, "analysis")
        fetch.assert_not_called()


class ExecutePlanTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_errors_surface_in_task_results(self):
        plan = ResearchPlan(
            question="q", sub_tasks=[make_task(sources=["financial_api"])]
        )
        with mock.patch.object(
            researcher, "get_financial_metrics",
            new=AsyncMock(side_effect=RuntimeError("no credits")),
        ):
            results = await researcher.execute_plan(plan)

        self.assertEqual(plan.sub_tasks[0].status, TaskStatus.FAILED)
        self.assertIn("no credits", results[1])


if __name__ == "__main__":
    unittest.main()
