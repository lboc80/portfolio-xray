"""The reference scenario: fakes configured exactly as the fixture was built.

Both ``tests/tools/make_reference.py`` (which runs the legacy script) and the
regression tests (which run the port) build their fakes from here, so the two
sides see identical inputs, including the deliberate failure modes that route
the code through its fallbacks:

* justETF is down for the core world ETF and the sector ETF, so both come
  from Yahoo; the core's own Yahoo ticker is delisted and the alternative
  listing is used; the sector ETF's first Yahoo call is rate-limited (retry),
  its series carries a two-day bad-data spike and an early level shift that
  the proxy-consistency check must repair during the splice (its direct
  history is shorter than ten years), and its market price is 20 % off the
  broker price so the mark-to-market falls back to the CSV.
* the iShares download of the sector ETF answers HTML (static fallback with
  partial coverage), the EM ETF's iShares id is down (SPDR Excel fallback) and
  the Italian Xtrackers locale fails (English locale fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from portfolio_analyzer.testing.fakes import FakeHttp, FakeYahoo, ecb_route, justetf_routes
from portfolio_analyzer.testing.issuer_fakes import IssuerFakes
from portfolio_analyzer.testing.synthetic import (
    SyntheticMarket,
    inject_level_shift,
    inject_transient_spike,
)
from portfolio_analyzer.testing.universe import AS_OF, FX_KEY, example_market

__all__ = ["ReferenceScenario", "reference_scenario"]

JUSTETF_DOWN = {"IE00B4L5Y983", "IE00B3WJKG14"}
YAHOO_DELISTED = {"EUNL.DE"}
YAHOO_FLAKY = {"QDVE.DE": 1}
ISHARES_HTML = {"280510"}
ISHARES_DOWN = {"264659"}
DWS_FAILING_LOCALES = {"ITA/ITA"}


@dataclass
class ReferenceScenario:
    as_of: date
    market: SyntheticMarket
    fx: pd.Series
    yahoo: FakeYahoo
    http: FakeHttp


def _sector_anomalies(s: pd.Series) -> pd.Series:
    s = inject_level_shift(s, date(2015, 11, 20), date(2015, 12, 18), 0.85)
    return inject_transient_spike(s, date(2024, 3, 5), 0.20, days=2)


def reference_scenario(as_of: date = AS_OF) -> ReferenceScenario:
    market = example_market(as_of)
    fx = market.fx_series(FX_KEY, date(1999, 1, 4), 1.15, 0.08)
    yahoo = FakeYahoo(
        market,
        extra={FX_KEY: fx},
        unavailable=set(YAHOO_DELISTED),
        flaky=dict(YAHOO_FLAKY),
        anomalies={"QDVE.DE": [_sector_anomalies]},
    )
    http = FakeHttp()
    justetf_routes(http, market, unavailable=JUSTETF_DOWN)
    ecb_route(http, fx)
    IssuerFakes(
        ishares_html=set(ISHARES_HTML),
        ishares_down=set(ISHARES_DOWN),
        dws_failing_locales=set(DWS_FAILING_LOCALES),
        as_of=as_of.strftime("%d-%b-%Y"),
    ).register(http)
    return ReferenceScenario(as_of=as_of, market=market, fx=fx, yahoo=yahoo, http=http)
