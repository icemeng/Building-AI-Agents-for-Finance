"""
Tests for tools/sec_filings.py :: get_risk_factors.

Run from the Chapter 5 directory:

    .venv/Scripts/python -m unittest discover -s tests -v

No network access required: EDGAR responses are mocked with
httpx.MockTransport.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

# Same import setup as test_financial_data.py: src/common.py reads provider
# env vars at import time, so set dummies before importing the tools package.
CHAPTER_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CHAPTER_DIR / "src"

os.environ.setdefault("OPENAI_BASE_URL", "https://llm.invalid/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-llm-key")
os.environ.setdefault("FINANCIAL_DATASETS_API_KEY", "test-financial-key")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tools.sec_filings as sec_filings  # noqa: E402
from tools.sec_filings import get_risk_factors  # noqa: E402

# --- Mock EDGAR payloads -----------------------------------------------------

TICKERS_JSON = {
    "0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    "1": {"cik_str": 2488, "ticker": "AMD", "title": "ADVANCED MICRO DEVICES INC"},
}

SUBMISSIONS_JSON = {
    "filings": {
        "recent": {
            "form": ["10-Q", "10-K"],
            "accessionNumber": ["0001045810-24-000099", "0001045810-24-000029"],
            "filingDate": ["2024-05-01", "2024-02-21"],
            "primaryDocument": ["nvda-10q.htm", "nvda-20240128.htm"],
        }
    }
}

RISK_PARAGRAPH = (
    "Our business faces intense competition and rapid technological change. "
)
DOCUMENT_HTML = f"""
<html><head><style>.x{{color:red}}</style><script>var a=1;</script></head>
<body>
<p>Item 1A. Risk Factors 14</p>
<p>Item 1B. Unresolved Staff Comments 30</p>
<p>ITEM 1A. RISK FACTORS</p>
<p>{RISK_PARAGRAPH * 30}&amp; regulatory uncertainty.</p>
<p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p>
<p>None.</p>
</body></html>
"""

DOC_URL = (
    "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm"
)


def make_handler(tickers=None, submissions=None, doc_status=200):
    if tickers is None:
        tickers = TICKERS_JSON
    if submissions is None:
        submissions = SUBMISSIONS_JSON
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == sec_filings.COMPANY_TICKERS_URL:
            return httpx.Response(200, json=tickers)
        if url.startswith(sec_filings.EDGAR_COMPANY_URL):
            return httpx.Response(200, json=submissions)
        if "Archives/edgar/data" in url:
            return httpx.Response(doc_status, text=DOCUMENT_HTML)
        return httpx.Response(404, json={"error": f"unmocked url: {url}"})

    handler.seen_urls = seen_urls
    return handler


def patch_client(handler):
    """Route the module's httpx.AsyncClient through a MockTransport."""
    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client_cls(*args, **kwargs)

    return mock.patch.object(httpx, "AsyncClient", factory)


class StripHtmlTests(unittest.TestCase):
    def test_strips_tags_scripts_and_unescapes_entities(self):
        html_text = (
            "<html><head><style>.x{}</style><script>var a=1;</script></head>"
            "<body><p>Hello &amp;   goodbye</p></body></html>"
        )
        self.assertEqual(sec_filings._strip_html(html_text), "Hello & goodbye")


class ExtractRiskFactorsTests(unittest.TestCase):
    def test_primary_pattern_skips_toc_and_stops_at_next_item(self):
        text = (
            "Item 1A. Risk Factors 14 Item 1B. Unresolved Staff Comments 30 "
            "ITEM 1A. RISK FACTORS " + RISK_PARAGRAPH * 30 + "Item 1B. None"
        )
        section = sec_filings._extract_risk_factors(text)
        self.assertIsNotNone(section)
        self.assertIn("intense competition", section)
        self.assertNotIn("Unresolved Staff Comments 30", section)

    def test_fallback_for_standalone_risk_factors_heading(self):
        # Intel-style: no 'Item 1A' heading in the body, only a running head.
        text = (
            "MD&A 36 Risk Factors The following summarizes what we believe "
            "to be the material risks. " + "Risk text. " * 200
            + "Item 1B. Unresolved Staff Comments None"
        )
        section = sec_filings._extract_risk_factors(text)
        self.assertIsNotNone(section)
        self.assertTrue(section.startswith("summarizes what we believe"))

    def test_stub_section_returns_none(self):
        text = "Item 1A. Risk Factors Pages 37 - 51 Item 1B. None"
        self.assertIsNone(sec_filings._extract_risk_factors(text))

    def test_no_heading_returns_none(self):
        self.assertIsNone(sec_filings._extract_risk_factors("Just business text."))


class GetRiskFactorsTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_to_end_with_mocked_edgar(self):
        handler = make_handler()
        with patch_client(handler):
            result = await get_risk_factors("nvda")

        self.assertIn("Risk Factors for NVIDIA CORP (NVDA)", result)
        self.assertIn("Source: 10-K filed 2024-02-21 (accession 0001045810-24-000029)", result)
        self.assertIn("intense competition", result)
        self.assertIn("& regulatory uncertainty.", result)  # entity unescaped
        self.assertNotIn("None.", result)  # Item 1B content excluded

        urls = handler.seen_urls
        # CIK is zero-padded to 10 digits in the submissions URL.
        self.assertTrue(any("CIK0001045810.json" in u for u in urls))
        # Accession number dashes are removed in the document URL.
        self.assertIn(DOC_URL, urls)

    async def test_unknown_ticker_raises(self):
        with patch_client(make_handler()):
            with self.assertRaisesRegex(ValueError, "Ticker not found on SEC EDGAR: FAKE"):
                await get_risk_factors("FAKE")

    async def test_no_10k_filing_raises(self):
        submissions = {
            "filings": {
                "recent": {
                    "form": ["10-Q"],
                    "accessionNumber": ["0001045810-24-000099"],
                    "filingDate": ["2024-05-01"],
                    "primaryDocument": ["nvda-10q.htm"],
                }
            }
        }
        with patch_client(make_handler(submissions=submissions)):
            with self.assertRaisesRegex(ValueError, "No recent 10-K filing"):
                await get_risk_factors("NVDA")

    async def test_document_http_error_raises_clear_message(self):
        with patch_client(make_handler(doc_status=404)):
            with self.assertRaisesRegex(ValueError, "SEC EDGAR request failed for NVDA"):
                await get_risk_factors("NVDA")


if __name__ == "__main__":
    unittest.main()
