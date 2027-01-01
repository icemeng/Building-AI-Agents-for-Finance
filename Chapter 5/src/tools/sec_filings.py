"""
tools/sec_filings.py
=====================
SEC EDGAR integration for fetching filing content.

get_risk_factors resolves a ticker to its SEC CIK, locates the latest
10-K through the EDGAR submissions API, downloads the primary document
and extracts the Item 1A Risk Factors section. get_filing_summary uses
the EDGAR full-text search API (EFTS) for filing metadata.

EDGAR is a free public API — no key or credits required — but it
enforces a fair-access policy: a descriptive User-Agent header with a
contact email and a maximum request rate.

API docs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
"""

import html
import re

import httpx
from common import SEC_EDGAR_EMAIL

EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_FULL_TEXT_URL = "https://efts.sec.gov/LATEST/search-index"
EDGAR_COMPANY_URL = "https://data.sec.gov/submissions"
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

HEADERS = {
    "User-Agent": f"DeepSearchAgent/1.0 ({SEC_EDGAR_EMAIL})",
    "Accept": "application/json",
}


_RISK_FACTORS_START = re.compile(r"item\s*1a\s*[\.\-–:]?\s*risk factors", re.IGNORECASE)
_RISK_FACTORS_END = re.compile(r"item\s*(?:1b|2)\s*[\.\-–:]", re.IGNORECASE)
# Fallback for filers (e.g. Intel) that title the section with a standalone
# 'Risk Factors' running head followed by typical section-opening prose.
_FALLBACK_START = re.compile(
    r"\brisk factors\b\s+(?:the following|we believe|we face|you should|investing in|our business)",
    re.IGNORECASE,
)
MAX_EXCERPT_CHARS = 6000
MIN_SECTION_CHARS = 1000
SECTION_SCAN_LIMIT = 50000


def _strip_html(html_text: str) -> str:
    """Convert filing HTML to plain, whitespace-collapsed text."""
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html_text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _section_from(text: str, start: int) -> str:
    """Text from a section start to the next item heading (bounded)."""
    end_match = _RISK_FACTORS_END.search(text, start)
    end = end_match.start() if end_match else start + SECTION_SCAN_LIMIT
    return text[start:min(end, start + SECTION_SCAN_LIMIT)].strip()


def _extract_risk_factors(text: str) -> str | None:
    """Extract the Item 1A Risk Factors section from 10-K plain text.

    The table of contents also mentions 'Item 1A. Risk Factors', so the
    last occurrence is treated as the actual section heading. If that
    yields no substantive section, fall back to standalone 'Risk Factors'
    headings. Returns None rather than a stub excerpt.
    """
    matches = list(_RISK_FACTORS_START.finditer(text))
    primary = _section_from(text, matches[-1].end()) if matches else ""
    if len(primary) >= MIN_SECTION_CHARS:
        return primary

    best = ""
    for m in _FALLBACK_START.finditer(text):
        candidate = _section_from(text, m.end())
        if len(candidate) > len(best):
            best = candidate
    if len(best) >= MIN_SECTION_CHARS:
        return best

    return primary if len(primary) >= MIN_SECTION_CHARS else None


async def _fetch_json(client: httpx.AsyncClient, url: str) -> dict:
    resp = await client.get(url)
    resp.raise_for_status()
    return resp.json()


async def _lookup_cik(client: httpx.AsyncClient, ticker: str) -> tuple[int, str]:
    """Map a ticker to its SEC CIK and company name."""
    data = await _fetch_json(client, COMPANY_TICKERS_URL)
    for entry in data.values():
        if str(entry.get("ticker", "")).upper() == ticker:
            return int(entry["cik_str"]), entry.get("title", ticker)
    raise ValueError(f"Ticker not found on SEC EDGAR: {ticker}")


async def _latest_filing(client: httpx.AsyncClient, cik: int, form_type: str) -> dict:
    """Return the most recent filing of the given type (recent arrays are
    ordered most-recent-first, so the first match is the latest)."""
    data = await _fetch_json(client, f"{EDGAR_COMPANY_URL}/CIK{cik:010d}.json")
    recent = data.get("filings", {}).get("recent", {})
    for i, form in enumerate(recent.get("form", [])):
        if form == form_type:
            return {
                "accession": recent["accessionNumber"][i],
                "file_date": recent["filingDate"][i],
                "primary_document": recent["primaryDocument"][i],
            }
    raise ValueError(f"No recent {form_type} filing found for CIK {cik:010d}")


async def get_risk_factors(ticker: str) -> str:
    """Fetch risk factors from a company's latest 10-K filing.

    Resolves the ticker to its SEC CIK, locates the most recent 10-K via
    the EDGAR submissions API, downloads the primary document, and
    extracts the Item 1A Risk Factors section.

    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA').

    Returns:
        Formatted string with an excerpt of the risk factors section.
    Raises ValueError if the ticker, filing, or section cannot be found.
    """
    ticker = ticker.upper()
    try:
        async with httpx.AsyncClient(
            timeout=30.0, headers=HEADERS, follow_redirects=True
        ) as client:
            cik, company = await _lookup_cik(client, ticker)
            filing = await _latest_filing(client, cik, "10-K")
            accession = filing["accession"]
            doc_url = (
                f"{ARCHIVES_URL}/{cik}/{accession.replace('-', '')}/"
                f"{filing['primary_document']}"
            )
            resp = await client.get(doc_url)
            resp.raise_for_status()
    except httpx.HTTPError as e:
        raise ValueError(f"SEC EDGAR request failed for {ticker}: {e}") from e

    section = _extract_risk_factors(_strip_html(resp.text))
    if not section:
        raise ValueError(
            f"Could not locate Item 1A Risk Factors in the latest 10-K for {ticker}"
        )

    excerpt = section[:MAX_EXCERPT_CHARS]
    if len(section) > MAX_EXCERPT_CHARS:
        excerpt += "..."

    return (
        f"Risk Factors for {company} ({ticker})\n"
        f"Source: 10-K filed {filing['file_date']} (accession {accession})\n"
        f"{'=' * 50}\n\n"
        f"{excerpt}\n\n"
        f"Note: Excerpt from Item 1A of the filing. Full document: {doc_url}"
    )


async def get_filing_summary(ticker: str, filing_type: str = "10-K") -> str:
    """Fetch a summary of the most recent filing of a given type.

    Args:
        ticker: Stock ticker symbol.
        filing_type: SEC filing type ('10-K', '10-Q', '8-K').

    Returns:
        Summary text from the filing. Raises ValueError on retrieval failure.
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                "https://efts.sec.gov/LATEST/search-index",
                params={
                    "q": f'"{ticker}"',
                    "forms": filing_type,
                    "dateRange": "custom",
                    "startdt": "2024-01-01",
                },
                headers=HEADERS,
            )

            if resp.status_code == 200:
                data = resp.json()
                hits = data.get("hits", {}).get("hits", [])

                if hits:
                    filing = hits[0].get("_source", {})
                    return (
                        f"Filing: {filing_type} for {ticker}\n"
                        f"Filed: {filing.get('file_date', 'Unknown')}\n"
                        f"Entity: {filing.get('entity_name', ticker)}\n"
                    )

        raise ValueError(f"No {filing_type} filing found for {ticker} in recent filings.")

    except Exception as e:
        raise ValueError(f"Error searching for {filing_type} filing") from e
