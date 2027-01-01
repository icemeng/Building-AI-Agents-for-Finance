"""
Tests for tools/financial_data.py :: get_financial_metrics.

Run from the Chapter 5 directory:

    .venv/Scripts/python -m unittest discover -s tests -v

No network access or real API keys required: HTTP is mocked with
httpx.MockTransport.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

# ---------------------------------------------------------------------------
# Import setup
#
# tools/financial_data.py does `from common import ...`. With src/ on the
# path that resolves to src/common.py, which reads provider env vars at
# import time (os.environ['OPENAI_BASE_URL'], os.environ['OPENAI_API_KEY']).
# Set dummies BEFORE importing so the suite does not depend on local env.
# ---------------------------------------------------------------------------
CHAPTER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CHAPTER_DIR / "src"

os.environ.setdefault("OPENAI_BASE_URL", "https://llm.invalid/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-llm-key")
os.environ.setdefault("FINANCIAL_DATASETS_API_KEY", "test-financial-key")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tools.financial_data as financial_data  # noqa: E402
from tools.financial_data import get_financial_metrics  # noqa: E402

TEST_API_KEY = os.environ["FINANCIAL_DATASETS_API_KEY"]

# --- Mock API payloads ------------------------------------------------------

INCOME_STATEMENTS = [
    {
        "company_name": "NVIDIA",
        "report_period": "2025-01-26",
        "revenue": 130_497_000_000,
        "earnings_per_share_diluted": 2.94,
        "gross_profit": 96_858_000_000,
        "operating_income": 81_453_000_000,
    },
    {
        "company_name": "NVIDIA",
        "report_period": "2024-01-28",
        "revenue": 60_922_000_000,
        "earnings_per_share_diluted": 1.19,
        "gross_profit": 44_301_000_000,
        "operating_income": 32_972_000_000,
    },
]


def make_handler(income=None, price=174.0, market_cap=4_200_000_000_000, status=200):
    """Build a MockTransport handler routing the three API endpoints.

    Every request must carry the X-API-Key header (financial_data.py:56).
    """
    if income is None:
        income = INCOME_STATEMENTS

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-API-Key") == TEST_API_KEY, (
            f"missing/incorrect X-API-Key header: {dict(request.headers)}"
        )
        path = request.url.path
        if path == "/financials/income-statements":
            return httpx.Response(status, json={"income_statements": income})
        if path == "/prices/snapshot":
            return httpx.Response(status, json={"snapshot": {"price": price}})
        if path == "/financial-metrics/snapshot":
            return httpx.Response(status, json={"snapshot": {"market_cap": market_cap}})
        return httpx.Response(404, json={"error": f"unmocked path: {path}"})

    return handler


def patch_client(handler):
    """Route the module's httpx.AsyncClient through a MockTransport."""
    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client_cls(*args, **kwargs)

    return mock.patch.object(httpx, "AsyncClient", factory)


class GetFinancialMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_normalizes_and_derives_metrics(self):
        with patch_client(make_handler()):
            m = await get_financial_metrics("nvda")

        self.assertEqual(m.ticker, "NVDA")  # uppercased
        self.assertEqual(m.company_name, "NVIDIA")
        self.assertEqual(m.revenue, 130497.0)  # raw USD -> millions
        self.assertAlmostEqual(m.revenue_growth, 114.2, places=1)  # %
        self.assertEqual(m.eps, 2.94)
        self.assertAlmostEqual(m.pe_ratio, 59.2, places=1)  # 174.0 / 2.94
        self.assertEqual(m.gross_margin, 74.2)
        self.assertEqual(m.operating_margin, 62.4)
        self.assertEqual(m.market_cap, 4200.0)  # raw USD -> billions
        self.assertEqual(m.period, "2025-01-26")  # report_period, not frequency

    async def test_no_income_data_raises_value_error(self):
        with patch_client(make_handler(income=[])):
            with self.assertRaisesRegex(ValueError, "No income statement data found"):
                await get_financial_metrics("FAKE")

    async def test_missing_required_revenue_raises(self):
        statement = {k: v for k, v in INCOME_STATEMENTS[0].items() if k != "revenue"}
        with patch_client(make_handler(income=[statement])):
            with self.assertRaisesRegex(ValueError, "Missing required financial field: revenue"):
                await get_financial_metrics("NVDA")

    async def test_malformed_revenue_raises(self):
        statement = dict(INCOME_STATEMENTS[0], revenue="not-a-number")
        with patch_client(make_handler(income=[statement])):
            with self.assertRaisesRegex(ValueError, "Invalid financial field: revenue"):
                await get_financial_metrics("NVDA")

    async def test_single_year_of_data_has_no_growth(self):
        with patch_client(make_handler(income=INCOME_STATEMENTS[:1])):
            m = await get_financial_metrics("NVDA")
        self.assertIsNone(m.revenue_growth)

    async def test_negative_eps_yields_no_pe_ratio(self):
        statement = dict(INCOME_STATEMENTS[0], earnings_per_share_diluted=-1.5)
        with patch_client(make_handler(income=[statement, INCOME_STATEMENTS[1]])):
            m = await get_financial_metrics("NVDA")
        self.assertEqual(m.eps, -1.5)
        self.assertIsNone(m.pe_ratio)

    async def test_missing_price_yields_no_pe_ratio(self):
        with patch_client(make_handler(price=None)):
            m = await get_financial_metrics("NVDA")
        self.assertIsNone(m.pe_ratio)

    async def test_eps_falls_back_to_basic_when_diluted_missing(self):
        statement = dict(INCOME_STATEMENTS[0])
        del statement["earnings_per_share_diluted"]
        statement["earnings_per_share"] = 2.90
        with patch_client(make_handler(income=[statement, INCOME_STATEMENTS[1]])):
            m = await get_financial_metrics("NVDA")
        self.assertEqual(m.eps, 2.90)

    async def test_http_error_status_propagates(self):
        with patch_client(make_handler(status=401)):
            with self.assertRaises(httpx.HTTPStatusError):
                await get_financial_metrics("NVDA")


class MissingConfigTests(unittest.IsolatedAsyncioTestCase):
    """Fail-fast behavior when configuration is missing."""

    async def test_missing_api_key_fails_before_any_http(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json={})

        with mock.patch.object(financial_data, "FINANCIAL_DATASETS_API_KEY", None):
            with patch_client(handler):
                with self.assertRaisesRegex(
                    RuntimeError, "FINANCIAL_DATASETS_API_KEY is not set"
                ):
                    await financial_data.get_financial_metrics("NVDA")
        self.assertEqual(calls, [], "no HTTP request should be made without an API key")

    async def test_missing_api_key_raises_in_get_price_history(self):
        with mock.patch.object(financial_data, "FINANCIAL_DATASETS_API_KEY", None):
            with self.assertRaisesRegex(
                RuntimeError, "FINANCIAL_DATASETS_API_KEY is not set"
            ):
                await financial_data.get_price_history("NVDA")


class CommonConfigTests(unittest.TestCase):
    """src/common.py::_require_env fails fast with a clear message."""

    def test_require_env_raises_clear_error_for_missing_var(self):
        import common

        with self.assertRaisesRegex(RuntimeError, "MISSING_TEST_VAR"):
            common._require_env("MISSING_TEST_VAR")

    def test_require_env_returns_value_when_set(self):
        import common

        with mock.patch.dict(os.environ, {"PRESENT_TEST_VAR": "abc"}):
            self.assertEqual(common._require_env("PRESENT_TEST_VAR"), "abc")


if __name__ == "__main__":
    unittest.main()
