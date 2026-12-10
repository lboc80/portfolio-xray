"""Load and validate a YAML configuration.

:func:`load_config` reads the file, applies the normalisations the legacy
applied to external files (currency maps that do not sum to one), builds the
:class:`~portfolio_analyzer.config.models.AppConfig` and runs the cross-field
checks. Structural problems raise
:class:`ConfigError` with every message at once; soft problems come back as
diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from portfolio_analyzer.config.models import AppConfig
from portfolio_analyzer.diagnostics import Diagnostics

__all__ = ["ConfigError", "LoadedConfig", "load_config", "load_config_dict", "validate"]

CURRENCY_SUM_TOLERANCE = 0.02


class ConfigError(ValueError):
    """The configuration cannot be used; the message lists every problem."""


@dataclass(frozen=True)
class LoadedConfig:
    config: AppConfig
    diagnostics: Diagnostics
    path: Path | None = None


def load_config(path: str | Path) -> LoadedConfig:
    """Read a YAML file into a validated configuration."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read configuration {p}: {e}") from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"{p}: invalid YAML: {e}") from e
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: the top level must be a mapping")
    loaded = load_config_dict(data)
    return LoadedConfig(config=loaded.config, diagnostics=loaded.diagnostics, path=p)


def load_config_dict(data: Mapping[str, object]) -> LoadedConfig:
    """Build and validate a configuration from an already parsed mapping."""
    diagnostics = Diagnostics()
    data = _normalise_currency_maps(data, diagnostics)
    try:
        config = AppConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_format_validation_error(e)) from e
    errors = validate(config, diagnostics)
    if errors:
        raise ConfigError("configuration is inconsistent:\n  - " + "\n  - ".join(errors))
    return LoadedConfig(config=config, diagnostics=diagnostics)


def _format_validation_error(e: ValidationError) -> str:
    lines = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "<root>"
        lines.append(f"{loc}: {err['msg']}")
    return "invalid configuration:\n  - " + "\n  - ".join(lines)


def _normalise_currency_maps(data: Mapping[str, Any], diagnostics: Diagnostics) -> dict[str, Any]:
    """Rows that do not sum to one within 2 % are rescaled (legacy behaviour
    for external currency maps); non-positive rows are dropped."""
    instruments = data.get("instruments")
    if not isinstance(instruments, dict):
        return dict(data)
    out = dict(data)
    out["instruments"] = {}
    for isin, inst in instruments.items():
        if not isinstance(inst, dict) or not isinstance(inst.get("currency_exposure"), dict):
            out["instruments"][isin] = inst
            continue
        inst = dict(inst)
        try:
            row = {str(k): float(v) for k, v in inst["currency_exposure"].items()}
        except (TypeError, ValueError):
            out["instruments"][isin] = inst
            continue
        total = sum(row.values())
        if total <= 0:
            diagnostics.warn(
                "currency_map_dropped",
                f"{isin}: currency exposure does not sum to a positive value, ignored",
                isin=isin,
            )
            inst.pop("currency_exposure")
        elif abs(total - 1.0) > CURRENCY_SUM_TOLERANCE:
            diagnostics.info(
                "currency_map_normalised",
                f"{isin}: currency exposure sums to {total:.3f}, rescaled to 1.0",
                isin=isin,
                total=total,
            )
            inst["currency_exposure"] = {k: v / total for k, v in row.items()}
        out["instruments"][isin] = inst
    return out


def validate(config: AppConfig, diagnostics: Diagnostics | None = None) -> list[str]:
    """Cross-field checks. Returns blocking errors; soft findings go to
    ``diagnostics``."""
    diagnostics = Diagnostics() if diagnostics is None else diagnostics
    errors: list[str] = []
    instruments = config.instruments
    model = config.model

    if model.bounds_mode == "fixed":
        missing = [i for i, c in instruments.items() if c.bounds is None]
        errors.extend(
            f"{_label(config, i)}: missing bounds (bounds_mode is fixed)" for i in missing
        )
        with_bounds = [c.bounds for c in instruments.values() if c.bounds is not None]
        if with_bounds and not missing:
            lo = sum(b[0] for b in with_bounds)
            hi = sum(b[1] for b in with_bounds)
            if lo > 1.0 or hi < 1.0:
                errors.append(
                    f"bounds are infeasible: minimums sum to {lo:.0%}, maximums to {hi:.0%}"
                    " (need min <= 100% <= max)"
                )

    for isin, inst in instruments.items():
        if inst.currency_exposure is None:
            diagnostics.info(
                "no_currency_map",
                f"{_label(config, isin)}: no currency exposure,"
                " excluded from the currency analysis",
                isin=isin,
            )
        if inst.proxy is None and inst.proxy_fallback is not None:
            errors.append(f"{_label(config, isin)}: proxy_fallback without proxy")

    bl = model.black_litterman
    if bl.benchmark is not None and config.resolve_key(bl.benchmark) is None:
        if bl.prior == "capm":
            errors.append(
                f"black_litterman.benchmark {bl.benchmark!r} is not a configured instrument"
            )
        else:
            diagnostics.warn(
                "unknown_benchmark",
                f"black_litterman.benchmark {bl.benchmark!r} is not a configured instrument",
                key=bl.benchmark,
            )
    if bl.benchmark is None and bl.prior == "capm":
        errors.append("black_litterman.prior is capm but no benchmark is configured")

    for n, view in enumerate(config.views, 1):
        keys = [view.asset] + ([view.benchmark] if view.benchmark else [])
        for key in keys:
            if config.resolve_key(key) is None:
                diagnostics.warn(
                    "unknown_view_asset",
                    f"view {n}: {key!r} is not a configured instrument, the view will be skipped",
                    key=key,
                )
    for key in config.scenarios.core:
        if config.resolve_key(key) is None:
            diagnostics.warn(
                "unknown_scenario_instrument",
                f"scenarios.core: {key!r} is not a configured instrument",
                key=key,
            )
    for scen in config.scenarios.frontier:
        for key in list(scen.sell) + list(scen.buy):
            if config.resolve_key(key) is None:
                diagnostics.warn(
                    "unknown_scenario_instrument",
                    f"frontier scenario {scen.name!r}: {key!r} is not a configured instrument,"
                    " the scenario will be skipped",
                    key=key,
                )
        if scen.buy and abs(sum(scen.buy.values()) - 1.0) > 1e-6:
            diagnostics.info(
                "scenario_buy_rescaled",
                f"frontier scenario {scen.name!r}: buy shares sum to"
                f" {sum(scen.buy.values()):.3f}, rescaled",
            )
    for stress in model.stress.parametric:
        for key in stress.extra:
            if config.resolve_key(key) is None:
                diagnostics.warn(
                    "unknown_scenario_instrument",
                    f"stress scenario {stress.name!r}: {key!r} is not a configured instrument",
                    key=key,
                )
    for bond in config.bonds:
        if bond.accrual_start is not None and bond.accrual_start >= bond.maturity:
            errors.append(f"bond {bond.isin}: accrual_start is not before maturity")
        for period in bond.step_up:
            if period.start >= period.end:
                errors.append(f"bond {bond.isin}: step-up period {period.start} >= {period.end}")
    return errors


def _label(config: AppConfig, isin: str) -> str:
    inst = config.instruments.get(isin)
    if inst and inst.ticker:
        return f"{isin} ({inst.ticker})"
    return isin
