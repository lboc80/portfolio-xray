"""Every figure of the report, as :class:`~.model.Chart` blocks.

Each function takes plain data (numbers, series, frames) and a translator, and
returns a chart whose ``draw`` builds a fresh matplotlib figure on demand. The
figures are built without pyplot, so nothing accumulates in global state.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from portfolio_analyzer.models.frontier import FrontierPoints, random_cloud
from portfolio_analyzer.report.i18n import Translator
from portfolio_analyzer.report.model import Chart

Colour = tuple[float, float, float]
"""An RGB colour, each channel in 0-1."""

__all__ = [
    "breakdown_bars",
    "currency_bars",
    "efficient_frontier",
    "factor_bars",
    "fund_colours",
    "fund_pie",
    "montecarlo_fan",
    "overlap_matrix",
    "risk_contributions",
    "top_companies",
    "underwater",
    "venn_pages",
]

A4 = (8.27, 11.69)
_TAB10: list[Colour] = colormaps["tab10"].colors  # type: ignore[attr-defined]

# Short codes for the countries that show up most in equity look-through.
_COUNTRY_CODES = {
    "United States": "USA",
    "United Kingdom": "UK",
    "Japan": "JPN",
    "South Korea": "KOR",
    "Netherlands": "NLD",
    "China": "CHN",
    "Taiwan": "TWN",
    "Germany": "DEU",
    "France": "FRA",
    "Switzerland": "CHE",
    "Denmark": "DNK",
    "Canada": "CAN",
    "India": "IND",
    "Italy": "ITA",
    "Sweden": "SWE",
}


def _figure(size: tuple[float, float]) -> Figure:
    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    return figure


def _bare(ticker: str) -> str:
    """``VWCE.DE`` -> ``VWCE``."""
    return ticker.split(".")[0]


def fund_colours(values: Mapping[str, float]) -> dict[str, Colour]:
    """One colour per fund, in decreasing order of value (shared by the pie and
    the Venn pages, so a fund keeps its colour)."""
    ranked = sorted(values, key=lambda f: -values[f])
    return {fund: _TAB10[i % len(_TAB10)] for i, fund in enumerate(ranked)}


# ----------------------------------------------------------------- allocation
def fund_pie(values: Mapping[str, float], t: Translator, *, key: str = "fund-pie") -> Chart:
    ranked = sorted(values.items(), key=lambda kv: -kv[1])
    title = t("charts.fund_pie.title")

    def draw() -> Figure:
        fig = _figure((9, 6))
        ax = fig.add_subplot()
        ax.pie(
            [v for _, v in ranked],
            labels=[k for k, _ in ranked],
            autopct="%1.1f%%",
            startangle=90,
            colors=_TAB10,
            pctdistance=0.8,
            labeldistance=1.08,
        )
        ax.axis("equal")
        ax.set_title(title)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def currency_bars(
    exposure: Mapping[str, float], total_value: float, t: Translator, *, key: str = "currency"
) -> Chart:
    items = sorted(exposure.items(), key=lambda kv: -kv[1])
    title = t("charts.currency.title")

    def draw() -> Figure:
        fig = _figure((9, 6))
        ax = fig.add_subplot()
        ax.barh(
            [k for k, _ in items][::-1],
            [v / total_value * 100 for _, v in items][::-1],
            color="steelblue",
        )
        ax.set_xlabel(t("charts.currency.axis"))
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def factor_bars(betas: Mapping[str, float], t: Translator, *, key: str = "factors") -> Chart:
    names, values = list(betas), list(betas.values())
    title = t("charts.factors.title")

    def draw() -> Figure:
        fig = _figure((9, 6))
        ax = fig.add_subplot()
        ax.bar(names, values, color=["seagreen" if v >= 0 else "indianred" for v in values])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(t("charts.factors.axis"))
        ax.set_title(title)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


# ----------------------------------------------------------------------- risk
def risk_contributions(
    tickers: Sequence[str],
    capital_share: Sequence[float],
    risk_share: Sequence[float],
    portfolio_vol: float,
    t: Translator,
    *,
    key: str = "risk-contributions",
) -> Chart:
    """Capital against risk (PCTR) for each asset; shares are fractions."""
    title = t("charts.risk.title", vol=f"{portfolio_vol:.1%}")

    def draw() -> Figure:
        fig = _figure((11, 6))
        ax = fig.add_subplot()
        x = np.arange(len(tickers))
        width = 0.38
        ax.bar(
            x - width / 2,
            np.asarray(capital_share) * 100,
            width,
            label=t("charts.risk.capital"),
            color="lightsteelblue",
        )
        ax.bar(
            x + width / 2,
            np.asarray(risk_share) * 100,
            width,
            label=t("charts.risk.risk"),
            color="indianred",
        )
        ax.set_xticks(x, list(tickers), rotation=30, ha="right")
        ax.set_ylabel(t("charts.risk.axis"))
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def underwater(value: pd.Series, label: str, t: Translator, *, key: str = "underwater") -> Chart:
    """Drawdown from the running peak of a value series (``label`` names it)."""
    series = value.dropna()
    drawdown = (series / series.cummax() - 1.0) * 100
    title = t("charts.underwater.title", label=label)

    def draw() -> Figure:
        fig = _figure((11, 5))
        ax = fig.add_subplot()
        ax.fill_between(drawdown.index, drawdown.to_numpy(), 0, color="indianred", alpha=0.4)
        ax.plot(drawdown.index, drawdown.to_numpy(), color="darkred", lw=0.8)
        ax.set_ylabel(t("charts.underwater.axis"))
        ax.set_title(title)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def montecarlo_fan(
    trajectories: np.ndarray,
    initial: float,
    method: str,
    horizon_years: int,
    steps_per_year: int,
    t: Translator,
    *,
    key: str,
) -> Chart:
    """Percentile bands of a ``(simulations, steps)`` matrix; column 0 is the
    value after the first step, so the initial capital is prepended."""
    full = np.column_stack([np.full(trajectories.shape[0], initial), trajectories])
    x = np.arange(full.shape[1]) / steps_per_year
    title = t("charts.montecarlo.title", years=horizon_years, method=method)

    def draw() -> Figure:
        fig = _figure((11, 6))
        ax = fig.add_subplot()
        for low, high, alpha in [(5, 95, 0.15), (25, 75, 0.25)]:
            ax.fill_between(
                x,
                np.percentile(full, low, axis=0),
                np.percentile(full, high, axis=0),
                alpha=alpha,
                color="steelblue",
                label=f"P{low}-P{high}",
            )
        ax.plot(
            x,
            np.percentile(full, 50, axis=0),
            color="navy",
            lw=2,
            label=t("charts.montecarlo.median"),
        )
        ax.axhline(initial, color="gray", ls="--", lw=1, label=t("charts.montecarlo.initial"))
        ax.set_title(title)
        ax.set_xlabel(t("charts.montecarlo.years"))
        ax.set_ylabel(t("charts.montecarlo.value"))
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    current: tuple[float, float],
    points: FrontierPoints,
    risk_free: float,
    t: Translator,
    *,
    n_portfolios: int,
    seed: int,
    period: str | None = None,
    key: str = "efficient-frontier",
) -> Chart:
    """Random-portfolio cloud, constrained frontier, optimal points and the
    capital market line. ``current`` is ``(return, volatility)``."""
    cloud = random_cloud(list(mu.index), mu, cov, n_portfolios, seed, risk_free)
    title = t("charts.frontier.title", period=f" [{period}]" if period else "")

    def draw() -> Figure:
        fig = _figure((12, 8))
        ax = fig.add_subplot()
        scatter = ax.scatter(
            cloud[0], cloud[1], c=cloud[2], cmap="viridis", marker="o", s=10, alpha=0.25
        )
        fig.colorbar(scatter, ax=ax, label=t("charts.frontier.sharpe"))
        if len(points.frontier_vol):
            order = np.argsort(points.frontier_vol)
            ax.plot(
                points.frontier_vol[order],
                points.frontier_ret[order],
                color="black",
                lw=2,
                label=t("charts.frontier.curve"),
            )
        ax.scatter(
            current[1],
            current[0],
            marker="*",
            color="red",
            s=420,
            label=t("charts.frontier.current"),
            edgecolor="black",
            zorder=5,
        )
        if (low := points.min_vol) is not None:
            ax.scatter(
                low.vol,
                low.ret,
                marker="o",
                color="dodgerblue",
                s=160,
                edgecolor="black",
                zorder=5,
                label=t("charts.frontier.min_var"),
            )
            ax.annotate(
                t("charts.frontier.min_var"),
                (low.vol, low.ret),
                textcoords="offset points",
                xytext=(8, -12),
                fontsize=9,
            )
        if (best := points.max_sharpe) is not None:
            ax.scatter(
                best.vol,
                best.ret,
                marker="D",
                color="gold",
                s=160,
                edgecolor="black",
                zorder=5,
                label=t("charts.frontier.max_sharpe"),
            )
            ax.annotate(
                t("charts.frontier.max_sharpe"),
                (best.vol, best.ret),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=9,
            )
            xs = np.linspace(0, float(cloud[0].max()), 50)
            slope = (best.ret - risk_free) / best.vol
            ax.plot(
                xs,
                risk_free + slope * xs,
                "--",
                color="purple",
                lw=1.5,
                label=t("charts.frontier.cml"),
            )
        ax.scatter(
            0,
            risk_free,
            marker="s",
            color="green",
            s=80,
            zorder=5,
            label=t("charts.frontier.risk_free", rate=f"{risk_free:.1%}"),
        )
        ax.set_title(title)
        ax.set_xlabel(t("charts.frontier.x"))
        ax.set_ylabel(t("charts.frontier.y"))
        ax.legend(labelspacing=0.6, loc="best")
        ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


# ---------------------------------------------------------------- look-through
def top_companies(
    companies: pd.DataFrame,
    total_value: float,
    n: int,
    highlight: Collection[str],
    group: str,
    t: Translator,
    *,
    key: str = "top-companies",
) -> Chart:
    """Largest ``n`` companies as a share of the whole portfolio. ``companies``
    has the columns of ``lookthrough.aggregate.COMPANY_COLUMNS`` (largest
    first); ``highlight`` lists the company names drawn in gold."""
    top = companies.head(n).iloc[::-1]
    labels = [
        f"{str(name)[:28]} ({_COUNTRY_CODES.get(str(c), str(c)[:3].upper())})"
        for name, c in zip(top["company"], top["country"], strict=True)
    ]
    shares = (top["value"] / total_value * 100).to_numpy()
    colours = ["#b8860b" if name in highlight else "darkslateblue" for name in top["company"]]
    title = t("charts.companies.title", n=len(top), group=group)

    def draw() -> Figure:
        fig = _figure((10, max(6.0, 0.28 * len(top) + 1.5)))
        ax = fig.add_subplot()
        ax.barh(labels, shares, color=colours)
        ax.set_xlabel(t("charts.companies.axis"))
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def breakdown_bars(
    shares: pd.Series, n: int, title: str, axis: str, t: Translator, *, key: str
) -> Chart:
    """Bars of a share-per-name series (percent), the ``n`` largest plus an
    "others" bar. Names are shown as they come: translate them first."""
    s = shares.sort_values(ascending=False)
    if len(s) > n:
        s = pd.concat([s.head(n), pd.Series({t("charts.breakdown.others"): s.iloc[n:].sum()})])
    s = s.iloc[::-1]

    def draw() -> Figure:
        fig = _figure((9, max(5.0, 0.35 * len(s) + 1.5)))
        ax = fig.add_subplot()
        ax.barh([str(i)[:28] for i in s.index], s.to_numpy(), color="steelblue")
        for y, v in enumerate(s.to_numpy()):
            ax.text(v, y, f" {v:.1f}%", va="center", fontsize=8)
        ax.set_xlabel(axis)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        return fig

    return Chart(key, title, draw)


def overlap_matrix(pairs: pd.DataFrame, t: Translator, *, key: str = "overlap-matrix") -> Chart:
    """Share of each fund (row) that also sits in the other (column); ``pairs``
    is the frame of ``lookthrough.overlap.pairwise_overlap``."""
    totals: dict[str, float] = {}
    for column_fund, column_value in (("fund_a", "value_a"), ("fund_b", "value_b")):
        for fund, value in zip(pairs[column_fund], pairs[column_value], strict=True):
            totals[str(fund)] = float(value)
    funds = sorted(totals, key=lambda f: -totals[f])
    position = {f: i for i, f in enumerate(funds)}
    n = len(funds)
    matrix = np.full((n, n), np.nan)
    np.fill_diagonal(matrix, 100.0)
    for a, b, share_a, share_b in zip(
        pairs["fund_a"], pairs["fund_b"], pairs["share_a"], pairs["share_b"], strict=True
    ):
        matrix[position[str(a)], position[str(b)]] = float(share_a) * 100
        matrix[position[str(b)], position[str(a)]] = float(share_b) * 100
    title = t("charts.overlap.matrix_title")

    def draw() -> Figure:
        side = 1.0 + 0.85 * n
        fig = _figure((side, side))
        ax = fig.add_subplot()
        ax.imshow(np.nan_to_num(matrix), cmap="Blues", vmin=0, vmax=100)
        names = [_bare(f) for f in funds]
        ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n), names, fontsize=8)
        for i in range(n):
            for j in range(n):
                v = matrix[i, j]
                text = "-" if np.isnan(v) else (f"{v:.0f}%" if v >= 0.5 else "<1%")
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if (not np.isnan(v) and v > 55) else "black",
                )
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        return fig

    return Chart(key, title.replace("\n", " "), draw)


def _draw_pair(
    ax: Axes,
    row: Mapping[str, Any],
    colours: Mapping[str, Colour],
    t: Translator,
    partial: Collection[str],
) -> None:
    a, b = str(row["fund_a"]), str(row["fund_b"])
    na, nb = _bare(a), _bare(b)
    ra, rb, d = float(row["radius_a"]), float(row["radius_b"]), float(row["distance"])
    for fund, centre, radius, fallback in ((a, 0.0, ra, "steelblue"), (b, d, rb, "darkorange")):
        colour = colours.get(fund, fallback)
        ax.add_patch(
            Circle((centre, 0), radius, facecolor=colour, alpha=0.45, edgecolor=colour, lw=1.2)
        )
    share_a, share_b = float(row["share_a"]), float(row["share_b"])
    # A fund almost entirely inside the other is named above its circle, else
    # the name would collide with the amount in the lens.
    for name, centre, radius, share, side in (
        (na, 0.0, ra, share_a, -1),
        (nb, d, rb, share_b, 1),
    ):
        if share > 0.75:
            ax.text(
                centre, radius * 1.12, name, ha="center", va="bottom", fontsize=8, fontweight="bold"
            )
        else:
            ax.text(
                centre + side * radius * 0.55,
                0,
                name,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
            )
    shared = float(row["shared_eur"])
    if shared > 0:
        x = (d + ra - rb) / 2.0 if d > abs(ra - rb) else (0 if ra < rb else d)
        ax.text(x, 0, f"{shared:,.0f}", ha="center", va="center", fontsize=6.5)
    m = max(ra, rb)
    ax.set_xlim(-ra - m * 0.20, max(ra, d + rb) + m * 0.20)
    ax.set_ylim(-m * 1.30, m * 1.42)
    ax.set_aspect("equal")
    ax.axis("off")
    note = f"  {t('charts.overlap.partial')}" if (a in partial or b in partial) else ""
    ax.set_title(
        t("charts.overlap.pair", a=na, b=nb, share_a=f"{share_a:.0%}", share_b=f"{share_b:.0%}")
        + note,
        fontsize=8,
        pad=6,
    )


def venn_pages(
    pairs: pd.DataFrame,
    geometry: pd.DataFrame,
    colours: Mapping[str, Colour],
    t: Translator,
    *,
    per_page: int = 8,
    partial: Collection[str] = (),
    key: str = "venn",
) -> list[Chart]:
    """Two-circle diagrams (area = capital, lens = shared EUR), ``per_page`` to
    an A4 page in two columns. ``pairs`` and ``geometry`` are the frames of
    ``pairwise_overlap`` and ``venn_geometry`` (same row order)."""
    per_page = max(2, per_page)
    rows: list[dict[str, Any]] = [
        {str(k): v for k, v in {**p, **g}.items()}
        for p, g in zip(pairs.to_dict("records"), geometry.to_dict("records"), strict=True)
    ]
    blocks = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
    charts: list[Chart] = []
    for k, block in enumerate(blocks, start=1):
        suffix = f"  ({k}/{len(blocks)})" if len(blocks) > 1 else ""
        title = t("charts.overlap.venn_title") + suffix

        def draw(block: list[dict[str, Any]] = block, title: str = title) -> Figure:
            fig = _figure(A4)
            grid_rows = int(np.ceil(len(block) / 2))
            axes = np.atleast_1d(fig.subplots(grid_rows, 2)).ravel()
            fig.suptitle(title, fontsize=11, fontweight="bold", y=0.975)
            for ax, row in zip(axes, block, strict=False):
                _draw_pair(ax, row, colours, t, partial)
            for ax in axes[len(block) :]:
                ax.axis("off")
            fig.text(
                0.5,
                0.035,
                t("charts.overlap.note"),
                fontsize=6.5,
                color="dimgray",
                ha="center",
                wrap=True,
            )
            fig.tight_layout(rect=(0, 0.06, 1, 0.955))
            return fig

        charts.append(Chart(f"{key}-{k}", title, draw))
    return charts
