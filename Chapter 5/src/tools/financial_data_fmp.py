"""
tools/financial_data_fmp.py
===========================
Fetches structured financial metrics from Financial Modeling Prep (FMP).

Drop-in alternative to tools/financial_data.py (Financial Datasets API):
same CompanyMetrics contract and normalization —
- Revenue in millions USD
- Market cap in billions USD
- Margins as percentages (0-100)
- Growth rates as percentages

Uses the FMP "stable" API (the legacy v3 endpoints were retired in
August 2025). The quote endpoint supplies price, market cap and company
name in a single call, so only two endpoints are needed.

API docs: https://site.financialmodelingprep.com/developer/docs
"""

import math
from datetime import date, timedelta

import httpx
from common import CompanyMetrics, FINANCIAL_MODELING_PREP_API_KEY

API_BASE = "https://financialmodelingprep.com/stable"


def _api_params(params: dict) -> dict:
    """Add the API key to request params, failing fast if not configured."""
    if not FINANCIAL_MODELING_PREP_API_KEY:
        raise RuntimeError(
            "FINANCIAL_MODELING_PREP_API_KEY is not set. "
            "Add it to src/.env or export it before calling this tool."
        )
    return {**params, "apikey": FINANCIAL_MODELING_PREP_API_KEY}


def _number(data: dict, field: str, *, required: bool = False) -> float | None:
    """Preserve missing data; reject malformed/non-finite provider numbers."""
    value = data.get(field)
    if value is None:
        if required:
            raise ValueError(f"Missing required financial field: {field}")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid financial field: {field}")
    return float(value)


def _scaled(value: float | None, factor: float, digits: int = 1) -> float | None:
    return None if value is None else round(value * factor, digits)


async def get_financial_metrics(ticker: str) -> CompanyMetrics:
    """Fetch key financial metrics for a company via FMP.

    Retrieves the two most recent annual income statements and the current
    quote (price, market cap, company name), then computes derived metrics
    (P/E ratio, revenue growth, margins).

    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA', 'AMD', 'INTC').

    Returns:
        CompanyMetrics with normalized financial data.

    Raises:
        ValueError: If ticker not found or API returns an error.
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Fetch income statements (last 2 years for growth calculation)
        income_resp = await client.get(
            f"{API_BASE}/income-statement",
            params=_api_params({"symbol": ticker, "period": "annual", "limit": 2}),
        )
        income_resp.raise_for_status()
        income_data = income_resp.json()

        if not isinstance(income_data, list) or not income_data:
            raise ValueError(f"No income statement data found for {ticker}")

        # Fetch current quote (price, market cap, company name)
        quote_resp = await client.get(
            f"{API_BASE}/quote",
            params=_api_params({"symbol": ticker}),
        )
        quote_resp.raise_for_status()
        quotes = quote_resp.json()
        snapshot = quotes[0] if isinstance(quotes, list) and quotes else {}

    # FMP returns statements newest-first; sort defensively by period end date.
    income_data.sort(key=lambda s: s.get("date", ""), reverse=True)
    current = income_data[0]
    previous = income_data[1] if len(income_data) > 1 else None

    # Extract and normalize values
    revenue_raw = _number(current, "revenue", required=True)
    revenue = revenue_raw / 1_000_000  # Convert to millions

    eps = _number(current, "epsDiluted")
    if eps is None:
        eps = _number(current, "eps", required=True)
    price = _number(snapshot, "price")

    # Compute derived metrics
    revenue_growth = None
    if previous:
        prev_revenue = _number(previous, "revenue")
        if prev_revenue is not None and prev_revenue > 0:
            revenue_growth = ((revenue_raw - prev_revenue) / prev_revenue) * 100

    pe_ratio = None
    if eps > 0 and price is not None and price > 0:
        pe_ratio = price / eps

    gross_profit = _number(current, "grossProfit")
    operating_income = _number(current, "operatingIncome")
    gross_margin = None if not revenue_raw or gross_profit is None else round(gross_profit / revenue_raw * 100, 1)
    operating_margin = None if not revenue_raw or operating_income is None else round(operating_income / revenue_raw * 100, 1)
    market_cap = _scaled(_number(snapshot, "marketCap"), 1e-9)

    company_name = snapshot.get("name") or ticker
    # `date` is the fiscal period end date — never inferred.
    period = current.get("date")

    return CompanyMetrics(
        ticker=ticker.upper(),
        company_name=company_name,
        revenue=round(revenue, 1),
        revenue_growth=_scaled(revenue_growth, 1),
        eps=round(eps, 2),
        pe_ratio=_scaled(pe_ratio, 1),
        gross_margin=gross_margin,
        operating_margin=operating_margin,
        market_cap=market_cap,
        period=period,
    )


async def get_price_history(
    ticker: str, days: int = 30
) -> list[dict]:
    """Fetch recent daily price history from FMP.

    Args:
        ticker: Stock ticker symbol.
        days: Number of days of history to fetch.

    Returns:
        List of dicts with 'date', 'open', 'high', 'low', 'close', 'volume'.
    """
    today = date.today()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{API_BASE}/historical-price-eod/full",
            params=_api_params({
                "symbol": ticker,
                "from": (today - timedelta(days=days)).isoformat(),
                "to": today.isoformat(),
            }),
        )
        resp.raise_for_status()
        rows = resp.json()

    if not isinstance(rows, list):
        raise ValueError(f"No price history found for {ticker}")
    return [
        {k: row.get(k) for k in ("date", "open", "high", "low", "close", "volume")}
        for row in rows
    ]
