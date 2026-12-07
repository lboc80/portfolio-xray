"""Fill in what the configuration leaves out, from the portfolio file alone.

With no YAML (or a partial one) every fund of the export that the
configuration does not describe gets an :class:`InstrumentConfig` inferred
here, so ``analyze portfolio.csv`` runs without any setup:

* ``ticker``: the configured one, else the OpenFIGI listing (a position that
  cannot be priced is left out, with a warning);
* ``label``: the name in the export;
* ``cash_like``: a money-market name (``overnight``, ``money market``…) or
  investment focus in the fund facts, when a ``facts`` lookup is given;
* ``bounds``: the current weight in the fund sleeve ± ``model.bounds_delta``;
* everything else (proxy, currency exposure, look-through sources) stays
  unset and falls back to the engine defaults.

Bonds cannot be told apart from funds without help and cannot be modelled
without their terms, so a bond-looking line that is not configured is left
out with a warning. Every decision is written to the diagnostics.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from portfolio_analyzer.config.models import AppConfig, InstrumentConfig
from portfolio_analyzer.diagnostics import Diagnostics
from portfolio_analyzer.instruments.resolver import IsinResolver
from portfolio_analyzer.lookthrough.issuers.etfcompare import FundFacts
from portfolio_analyzer.portfolio.schema import Portfolio, Position

__all__ = ["complete_config", "is_bond_like", "is_cash_like"]

_BOND_NAME = re.compile(
    r"\b(BTP|BOT|CCT|CTZ|BUND|BUNDESANLEIHE|OAT|GILT|TREASURY|OBBLIGAZ\w*|GOVT)\b", re.I
)
_CASH_NAME = re.compile(
    r"\b(OVERNIGHT|MONEY\s+MARKET|MONETARIO|LIQUIDITY|ULTRA\s*SHORT|ESTR|€STR|EONIA)\b", re.I
)


def is_bond_like(name: str) -> bool:
    """The export name says government/corporate bond rather than fund."""
    return _BOND_NAME.search(name) is not None


def is_cash_like(name: str) -> bool:
    """The fund name says money market / overnight rate."""
    return _CASH_NAME.search(name) is not None


def complete_config(
    config: AppConfig,
    portfolio: Portfolio,
    resolver: IsinResolver,
    diagnostics: Diagnostics,
    facts: Callable[[str], FundFacts | None] | None = None,
) -> AppConfig:
    """``config`` plus an inferred entry for every fund it does not describe.

    Returns ``config`` itself when nothing had to be inferred.
    """
    instruments = dict(config.instruments)
    bonds = config.bond_isins
    skipped = False

    candidates: list[Position] = []
    for p in portfolio.positions:
        if p.isin in bonds:
            continue
        if p.isin not in instruments and is_bond_like(p.name):
            diagnostics.warn(
                "bond_not_configured",
                f"{p.isin} ({p.name}) looks like a bond: its terms cannot be inferred, so it is"
                " left out; describe it under `bonds:` to include it",
                isin=p.isin,
            )
            skipped = True
            continue
        candidates.append(p)

    wanted = [
        p.isin
        for p in candidates
        if p.isin not in instruments or instruments[p.isin].ticker is None
    ]
    tickers = resolver.resolve_many(wanted) if wanted else {}

    inferred: list[Position] = []
    cash_by_facts: set[str] = set()
    for p in candidates:
        existing = instruments.get(p.isin)
        if existing is not None and existing.ticker is not None:
            continue
        ticker = tickers.get(p.isin)
        if ticker is None:
            if existing is None:
                diagnostics.warn(
                    "instrument_unresolved",
                    f"{p.isin} ({p.name}): no price ticker found, so it is left out; add it"
                    " under `instruments:` with a `ticker:`",
                    isin=p.isin,
                )
                skipped = True
            continue
        if existing is not None:
            instruments[p.isin] = existing.model_copy(update={"ticker": ticker})
            diagnostics.info(
                "ticker_resolved", f"{p.isin}: ticker {ticker} (OpenFIGI)", isin=p.isin
            )
        else:
            by_name = is_cash_like(p.name)
            by_facts = False
            if not by_name and facts is not None:
                known = facts(p.isin)
                by_facts = known is not None and is_cash_like(known.focus)
            instruments[p.isin] = InstrumentConfig(
                ticker=ticker, label=p.name, cash_like=by_name or by_facts
            )
            if by_facts:
                cash_by_facts.add(p.isin)
            inferred.append(p)

    if inferred:
        sleeve = {p.isin: p.value for p in portfolio.positions if p.isin in instruments}
        total = sum(sleeve.values())
        delta = config.model.bounds_delta
        for p in inferred:
            weight = sleeve[p.isin] / total if total > 0 else 0.0
            bounds = (max(0.0, weight - delta), min(1.0, weight + delta))
            current = instruments[p.isin]
            instruments[p.isin] = current.model_copy(update={"bounds": bounds})
            traits = []
            if current.cash_like:
                traits.append(
                    "cash-like by fund facts" if p.isin in cash_by_facts else "cash-like by name"
                )
            diagnostics.info(
                "instrument_inferred",
                f"{p.isin} ({p.name}): ticker {current.ticker}, "
                f"bounds {bounds[0]:.1%}-{bounds[1]:.1%} around the current weight"
                + (f", {', '.join(traits)}" if traits else ""),
                isin=p.isin,
            )

    update: dict[str, object] = {}
    if instruments != config.instruments:
        update["instruments"] = instruments
    if skipped and not config.instruments:
        update["portfolio"] = config.portfolio.model_copy(update={"unknown_isin": "warn"})
    return config.model_copy(update=update) if update else config
