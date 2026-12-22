"""Render an inferred configuration as a commented YAML draft.

``portfolio-xray init`` writes this file so that what ``analyze`` would
infer on every run can be reviewed, edited and kept. Only the sections the
inference fills in (``portfolio``, ``instruments`` and ``bonds``) are
written; the lines the inference had to leave out are listed as comments, with the reason.
"""

from __future__ import annotations

import re

import yaml

from portfolio_xray.config.models import AppConfig
from portfolio_xray.diagnostics import Diagnostic, Diagnostics

__all__ = ["left_out", "render_draft"]

_LEFT_OUT = ("bond_not_configured", "instrument_unresolved", "fund_without_prices")
_DECIMALS = 3


def left_out(diagnostics: Diagnostics) -> list[Diagnostic]:
    """The inference diagnostics about lines it could not include."""
    return [d for d in diagnostics if d.code in _LEFT_OUT]


def render_draft(
    config: AppConfig,
    names: dict[str, str],
    diagnostics: Diagnostics,
    source: str,
) -> str:
    """The YAML text for ``config``.

    ``names`` maps each ISIN to its name in the portfolio file (written as a
    comment next to the key), ``source`` is the file the draft comes from.
    """
    out = [
        f"# portfolio-xray configuration draft, inferred from {source}",
        "#",
        "# Review it, then run:  portfolio-xray analyze PORTFOLIO.csv --config THIS_FILE",
        "# Every value below is a guess: tickers come from OpenFIGI, labels from the",
        "# portfolio file, `bounds` are the current weight in the fund sleeve +/- the",
        "# model's `bounds_delta` (delete the line to have them follow the portfolio).",
        "# A young fund gets a long-history `proxy` on its index or market. Fields left",
        "# out (currency_exposure, holdings_sources...) use the engine defaults; see",
        "# examples/config.example.yaml for all of them.",
        "",
    ]

    skipped = left_out(diagnostics)
    if skipped or config.portfolio.unknown_isin != "error":
        out += ["portfolio:", f"  unknown_isin: {config.portfolio.unknown_isin}", ""]

    out.append("instruments:")
    for isin, inst in config.instruments.items():
        out.append(f"  {isin}:{_comment(names.get(isin))}")
        fields = inst.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
        if "bounds" in fields:
            fields["bounds"] = [round(b, _DECIMALS) for b in fields["bounds"]]
        for key, value in fields.items():
            out.append("    " + _line(key, value))
    if not config.instruments:
        out[-1] = "instruments: {}"

    if config.bonds:
        out += [
            "",
            "# Coupon and maturity come from Borsa Italiana or OpenFIGI. Correct them here",
            "# if a bond has rising coupons or a premium (see examples/config.example.yaml).",
            "bonds:",
        ]
        for bond in config.bonds:
            fields = bond.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
            for i, (key, value) in enumerate(fields.items()):
                out.append(("  - " if i == 0 else "    ") + _line(key, value))

    if skipped:
        out += ["", "# Left out of the analysis:"]
        out += [f"#   - {_one_line(d.message)}" for d in skipped]
    return "\n".join(out) + "\n"


def _line(key: str, value: object) -> str:
    """``key: value`` with lists and maps in flow style, and values quoted as
    YAML requires."""
    if isinstance(value, list | dict):
        flow = yaml.safe_dump(value, default_flow_style=True, width=1000, sort_keys=False)
        return f"{key}: {flow.strip()}"
    return yaml.safe_dump({key: value}, default_flow_style=False, width=1000).strip()


def _comment(name: str | None) -> str:
    return f"  # {_one_line(name)}" if name else ""


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
