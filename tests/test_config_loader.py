from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from portfolio_analyzer.config import ConfigError, load_config
from portfolio_analyzer.config.loader import load_config_dict

GOOD = textwrap.dedent(
    """
    portfolio:
      unknown_isin: warn
    instruments:
      IE00B4L5Y983:
        ticker: EUNL.DE
        bounds: [0.30, 0.65]
        proxy: URTH
        proxy_fallback: IOO
        currency_exposure: {USD: 0.70, EUR: 0.30}
      LU0290358497:
        ticker: XEON.DE
        bounds: [0.05, 1.0]
        cash_like: true
        currency_exposure: {EUR: 1.0}
        holdings_sources: []
      IE00B5BMR087:
        ticker: SXR8.DE
        bounds: [0.0, 0.25]
        holdings_sources:
          - type: ishares
            product_id: 253743
            slug: ishares-sp-500-b-ucits-etf-acc-fund
            note: direct
          - type: ssga
            ticker: spy5-gy
            note: proxy
          - type: mix
            parts:
              - source: {type: ishares, product_id: 251882}
                weight: 0.9
              - source:
                  type: static
                  holdings: [{name: Apple Inc, country: United States, weight: 10}]
                weight: 0.1
    bonds:
      - isin: IT0005547408
        name: BTP VALORE JUN27
        kind: step_up
        nominal: 8000
        accrual_start: 2023-06-13
        maturity: 2027-06-13
        step_up:
          - {start: 2023-06-13, end: 2025-06-13, rate: 0.0325}
          - {start: 2025-06-13, end: 2027-06-13, rate: 0.04}
        final_premium_pct: 0.5
        annual_vol: 0.02
    views:
      - asset: SXR8
        benchmark: EUNL.DE
        expected_return: 3%
        confidence: 25%
    scenarios:
      frontier:
        - name: Cash to core
          sell: {XEON.DE: 5000}
          buy: {EUNL.DE: 1.0}
    model:
      risk_free_rate: 0.03
      black_litterman:
        benchmark: IE00B4L5Y983
      monte_carlo:
        n_simulations: 500
    report:
      language: it
    """
)


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_good_file_loads(tmp_path: Path) -> None:
    loaded = load_config(write(tmp_path, GOOD))
    cfg = loaded.config
    assert loaded.path is not None and cfg.portfolio.unknown_isin == "warn"
    assert cfg.instruments["IE00B4L5Y983"].bounds == (0.30, 0.65)
    assert cfg.instruments["LU0290358497"].cash_like is True
    sources = cfg.instruments["IE00B5BMR087"].holdings_sources
    assert [s.type for s in sources] == ["ishares", "ssga", "mix"]
    assert sources[2].type == "mix" and sources[2].parts[1].source.type == "static"
    assert cfg.bonds[0].effective_coupon_freq == 4 and cfg.bonds[0].maturity.year == 2027
    assert cfg.views[0].expected_return == pytest.approx(0.03) and cfg.views[0].is_relative
    assert cfg.model.risk_free_rate == 0.03 and cfg.model.bl_rf == 0.03
    assert cfg.model.monte_carlo.n_simulations == 500 and cfg.model.monte_carlo.seed == 42
    assert cfg.report.language == "it"
    codes = loaded.diagnostics.codes()
    assert codes == ["no_currency_map"]  # SXR8 has no currency map: info only


def test_currency_map_normalisation() -> None:
    data = {
        "instruments": {
            "IE00B4L5Y983": {"bounds": [0, 1], "currency_exposure": {"USD": 0.6, "EUR": 0.3}},
            "LU0290358497": {"bounds": [0, 1], "currency_exposure": {"EUR": 0}},
            "IE00B5BMR087": {"bounds": [0, 1], "currency_exposure": {"USD": 0.99}},
        }
    }
    loaded = load_config_dict(data)
    inst = loaded.config.instruments
    assert inst["IE00B4L5Y983"].currency_exposure == pytest.approx({"USD": 2 / 3, "EUR": 1 / 3})
    assert inst["LU0290358497"].currency_exposure is None
    assert inst["IE00B5BMR087"].currency_exposure == {"USD": 0.99}  # within tolerance
    codes = loaded.diagnostics.codes()
    assert codes.count("currency_map_normalised") == 1
    assert codes.count("currency_map_dropped") == 1
    assert codes.count("no_currency_map") == 1


def test_missing_bounds_and_infeasible_bounds() -> None:
    with pytest.raises(ConfigError, match="missing bounds"):
        load_config_dict({"instruments": {"IE00B4L5Y983": {"ticker": "EUNL.DE"}}})
    with pytest.raises(ConfigError, match="infeasible"):
        load_config_dict(
            {
                "instruments": {
                    "IE00B4L5Y983": {"bounds": [0.6, 0.7]},
                    "LU0290358497": {"bounds": [0.5, 0.6]},
                }
            }
        )
    with pytest.raises(ConfigError, match="infeasible"):
        load_config_dict(
            {
                "instruments": {
                    "IE00B4L5Y983": {"bounds": [0.0, 0.4]},
                    "LU0290358497": {"bounds": [0.0, 0.5]},
                }
            }
        )
    ok = load_config_dict(
        {
            "model": {"bounds_mode": "weight_pm_5"},
            "instruments": {"IE00B4L5Y983": {"ticker": "EUNL.DE"}},
        }
    )
    assert ok.config.instruments["IE00B4L5Y983"].bounds is None


def test_soft_and_hard_reference_checks() -> None:
    base = {"instruments": {"IE00B4L5Y983": {"ticker": "EUNL.DE", "bounds": [0, 1]}}}
    loaded = load_config_dict(
        {
            **base,
            "views": [{"asset": "ZZZZ", "expected_return": 0.05}],
            "scenarios": {
                "frontier": [{"name": "s", "sell": {"NOPE": "all"}, "buy": {"EUNL.DE": 0.5}}]
            },
            "model": {
                "black_litterman": {"benchmark": "NOPE"},
                "stress": {
                    "parametric": [{"name": "p", "market_shock": -0.1, "extra": {"NOPE": -0.1}}]
                },
            },
        }
    )
    codes = loaded.diagnostics.codes()
    assert "unknown_view_asset" in codes and "unknown_benchmark" in codes
    assert codes.count("unknown_scenario_instrument") == 2 and "scenario_buy_rescaled" in codes
    with pytest.raises(ConfigError, match="capm"):
        load_config_dict({**base, "model": {"black_litterman": {"prior": "capm"}}})
    with pytest.raises(ConfigError, match="not a configured instrument"):
        load_config_dict(
            {**base, "model": {"black_litterman": {"prior": "capm", "benchmark": "NOPE"}}}
        )
    with pytest.raises(ConfigError, match="proxy_fallback without proxy"):
        load_config_dict(
            {"instruments": {"IE00B4L5Y983": {"bounds": [0, 1], "proxy_fallback": "IOO"}}}
        )
    with pytest.raises(ConfigError, match="accrual_start"):
        load_config_dict(
            {
                "bonds": [
                    {
                        "isin": "IT0005547408",
                        "name": "b",
                        "kind": "zero_coupon",
                        "nominal": 1,
                        "maturity": "2027-01-01",
                        "accrual_start": "2028-01-01",
                    }
                ]
            }
        )


def test_structural_errors_are_readable(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"instruments\.IE00B4L5Y983\.bounds"):
        load_config_dict({"instruments": {"IE00B4L5Y983": {"bounds": [0.9, 0.1]}}})
    with pytest.raises(ConfigError, match=r"model\.risk_free_rate"):
        load_config_dict({"model": {"risk_free_rate": "high"}})
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(write(tmp_path, "instruments: [unclosed"))
    with pytest.raises(ConfigError, match="top level"):
        load_config(write(tmp_path, "- a\n- b\n"))
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
    assert load_config(write(tmp_path, "")).config.instruments == {}
