"""
Tests for tools/financial_data_fmp.py :: get_financial_metrics / get_price_history.

Run from the Chapter 5 directory:

    .venv/Scripts/python -m unittest discover -s tests -v

No network access or real API keys required: HTTP is mocked with
httpx.MockTransport. Payloads mirror the FMP "stable" API shapes.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

# Same import setup as the other test modules: src/common.py reads provider
# env vars at import time, so set dummies before importing the tools package.
CHAPTER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CHAPTER_DIR / "src"

os.environ.setdefault("OPENAI_BASE_URL", "https://llm.invalid/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-llm-key")
os.environ.setdefault("FINANCIAL_DATASETS_API_KEY", "test-financial-key")
os.environ.setdefault("FINANCIAL_MODELING_PREP_API_KEY", "test-fmp-key")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tools.financial_data_fmp as financial_data_fmp  # noqa: E402
from tools.financial_data_fmp import get_financial_metrics, get_price_history  # noqa: E402

TEST_API_KEY = os.environ["FINANCIAL_MODELING_PREP_API_KEY"]

# --- Mock FMP payloads (stable API shapes) ------------------------------------

INCOME_STATEMENTS = [
    {
        "date": "2025-01-26",
        "symbol": "NVDA",
        "period": "FY",
        "fiscalYear": "2025",
        "revenue": 130_497_000_000,
        "epsDiluted": 2.94,
        "eps": 2.97,
        "grossProfit": 96_858_000_000,
        "operatingIncome": 81_453_000_000,
    },
    {
        "date": "2024-01-28",
        "symbol": "NVDA",
        "period": "FY",
        "fiscalYear": "2024",
        "revenue": 60_922_000_000,
        "epsDiluted": 1.19,
        "eps": 1.21,
        "grossProfit": 44_301_000_000,
        "operatingIncome": 32_972_000_000,
    },
]

QUOTE = [
    {
        "symbol": "NVDA",
        "name": "NVIDIA Corporation",
        "price": 174.0,
        "marketCap": 4_200_000_000_000,
    }
]

PRICE_HISTORY = [
    {"date": "2026-01-30", "open": 191.21, "high": 194.49, "low": 189.47,
     "close": 191.13, "volume": 179489500, "change": -0.08},
    {"date": "2026-01-29", "open": 190.0, "high": 192.0, "low": 188.0,
     "close": 191.21, "volume": 150000000, "change": 1.21},
]


def make_handler(income=None, quote=None, history=None, status=200):
    """Build a MockTransport handler routing the FMP stable endpoints.

    Every request must carry the apikey query param.
    """
    if income is None:
        income = INCOME_STATEMENTS
    if quote is None:
        quote = QUOTE
    if history is None:
        history = PRICE_HISTORY

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("apikey") == TEST_API_KEY, (
            f"missing/incorrect apikey param: {request.url}"
        )
        path = request.url.path
        if path == "/stable/income-statement":
            return httpx.Response(status, json=income)
        if path == "/stable/quote":
            return httpx.Response(status, json=quote)
        if path == "/stable/historical-price-eod/full":
            return httpx.Response(status, json=history)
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


class GetFinancialMetricsFmpTests(unittest.IsolatedAsyncioTestCase):
    async def test_normalizes_and_derives_metrics(self):
        with patch_client(make_handler()):
            m = await get_financial_metrics("nvda")

        self.assertEqual(m.ticker, "NVDA")  # uppercased
        self.assertEqual(m.company_name, "NVIDIA Corporation")  # from quote
        self.assertEqual(m.revenue, 130497.0)  # raw USD -> millions
        self.assertAlmostEqual(m.revenue_growth, 114.2, places=1)  # %
        self.assertEqual(m.eps, 2.94)  # epsDiluted preferred over eps
        self.assertAlmostEqual(m.pe_ratio, 59.2, places=1)  # 174.0 / 2.94
        self.assertEqual(m.gross_margin, 74.2)
        self.assertEqual(m.operating_margin, 62.4)
        self.assertEqual(m.market_cap, 4200.0)  # raw USD -> billions
        self.assertEqual(m.period, "2025-01-26")  # fiscal period end date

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
        statement = dict(INCOME_STATEMENTS[0], epsDiluted=-1.5)
        with patch_client(make_handler(income=[statement, INCOME_STATEMENTS[1]])):
            m = await get_financial_metrics("NVDA")
        self.assertEqual(m.eps, -1.5)
        self.assertIsNone(m.pe_ratio)

    async def test_empty_quote_yields_no_pe_ratio_and_ticker_name(self):
        with patch_client(make_handler(quote=[])):
            m = await get_financial_metrics("NVDA")
        self.assertIsNone(m.pe_ratio)
        self.assertIsNone(m.market_cap)
        self.assertEqual(m.company_name, "NVDA")  # falls back to ticker

    async def test_eps_falls_back_to_basic_when_diluted_missing(self):
        statement = dict(INCOME_STATEMENTS[0])
        del statement["epsDiluted"]
        with patch_client(make_handler(income=[statement, INCOME_STATEMENTS[1]])):
            m = await get_financial_metrics("NVDA")
        self.assertEqual(m.eps, 2.97)  # basic eps

    async def test_statements_sorted_by_date_descending(self):
        # Oldest first in the payload — module must still pick the latest.
        with patch_client(make_handler(income=list(reversed(INCOME_STATEMENTS)))):
            m = await get_financial_metrics("NVDA")
        self.assertEqual(m.period, "2025-01-26")
        self.assertEqual(m.revenue, 130497.0)

    async def test_http_error_status_propagates(self):
        with patch_client(make_handler(status=429)):
            with self.assertRaises(httpx.HTTPStatusError):
                await get_financial_metrics("NVDA")

    async def test_missing_api_key_fails_before_any_http(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, json=[])

        with mock.patch.object(financial_data_fmp, "FINANCIAL_MODELING_PREP_API_KEY", None):
            with patch_client(handler):
                with self.assertRaisesRegex(
                    RuntimeError, "FINANCIAL_MODELING_PREP_API_KEY is not set"
                ):
                    await get_financial_metrics("NVDA")
        self.assertEqual(calls, [], "no HTTP request should be made without an API key")


class GetPriceHistoryFmpTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_normalized_price_rows(self):
        with patch_client(make_handler()):
            rows = await get_price_history("NVDA", days=30)

        self.assertEqual(len(rows), 2)
        self.assertEqual(
            set(rows[0].keys()), {"date", "open", "high", "low", "close", "volume"}
        )
        self.assertEqual(rows[0]["date"], "2026-01-30")
        self.assertEqual(rows[0]["close"], 191.13)
        # Provider-only fields (e.g. 'change') are dropped.
        self.assertNotIn("change", rows[0])

    async def test_missing_api_key_fails_fast(self):
        with mock.patch.object(financial_data_fmp, "FINANCIAL_MODELING_PREP_API_KEY", None):
            with self.assertRaisesRegex(
                RuntimeError, "FINANCIAL_MODELING_PREP_API_KEY is not set"
            ):
                await get_price_history("NVDA")


if __name__ == "__main__":
    unittest.main()
