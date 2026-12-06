"""Basic PDF report generated from a PortfolioAnalysis object using matplotlib.

This is a pragmatic first implementation (Phase 5 of the roadmap will replace
it with a full-featured report).  Every section is rendered as a formatted
matplotlib figure and saved into a single PdfPages file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ── palette ───────────────────────────────────────────────────────────────────

_BG = "#0d1117"
_CARD = "#161b22"
_ACCENT = "#6366f1"
_ACCENT2 = "#8b5cf6"
_FG = "#e2e8f0"
_SUB = "#94a3b8"
_GREEN = "#10b981"
_RED = "#ef4444"
_AMBER = "#f59e0b"

_TABLE_HEADER = "#1e293b"
_TABLE_ROW_ODD = "#0f172a"
_TABLE_ROW_EVEN = "#111827"


def _fig(title: str, figsize: tuple = (11, 7)) -> plt.Figure:
    fig = plt.figure(figsize=figsize, facecolor=_BG)
    fig.text(
        0.5,
        0.97,
        title,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=_FG,
    )
    return fig


def _table(
    ax: plt.Axes,
    headers: list[str],
    rows: list[list],
    col_widths: list[float] | None = None,
) -> None:
    ax.axis("off")
    if not rows:
        ax.text(
            0.5,
            0.5,
            "Nessun dato disponibile",
            ha="center",
            va="center",
            color=_SUB,
            transform=ax.transAxes,
        )
        return

    n_cols = len(headers)
    col_widths = col_widths or [1.0 / n_cols] * n_cols

    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#1e293b")
        if row == 0:
            cell.set_facecolor(_ACCENT)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(_TABLE_ROW_ODD if row % 2 else _TABLE_ROW_EVEN)
            cell.set_text_props(color=_FG)


def _cover_page(pdf: PdfPages, analysis: object) -> None:
    fig = plt.figure(figsize=(11, 8.5), facecolor=_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    # gradient band at top
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    grad = np.linspace(0, 1, 256).reshape(1, -1)
    cmap = LinearSegmentedColormap.from_list("pa", [_ACCENT, _ACCENT2])
    ax.imshow(
        grad, aspect="auto", cmap=cmap, extent=[0, 1, 0.82, 1.0], transform=ax.transAxes, zorder=0
    )

    ax.text(
        0.5,
        0.91,
        "Portfolio Analysis Report",
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold",
        color="white",
        transform=ax.transAxes,
        zorder=1,
    )

    total = getattr(analysis, "total_value", 0)
    as_of = getattr(analysis, "as_of", "n/a")
    n_etf = len(getattr(analysis, "tickers", []))
    n_bond = len(getattr(analysis, "bonds", []))

    lines = [
        ("Data analisi", str(as_of)),
        ("Valore totale", f"€ {total:,.2f}"),
        ("ETF / Fondi", str(n_etf)),
        ("Titoli obbligazionari", str(n_bond)),
    ]
    y = 0.68
    for label, value in lines:
        ax.text(
            0.35,
            y,
            label + ":",
            ha="right",
            va="center",
            fontsize=13,
            color=_SUB,
            transform=ax.transAxes,
        )
        ax.text(
            0.38,
            y,
            value,
            ha="left",
            va="center",
            fontsize=13,
            color=_FG,
            fontweight="bold",
            transform=ax.transAxes,
        )
        y -= 0.07

    ax.text(
        0.5,
        0.10,
        "Generato automaticamente da portfolio-analyzer  ·  "
        "Non costituisce consulenza finanziaria — vedi DISCLAIMER.md",
        ha="center",
        va="center",
        fontsize=8,
        color=_SUB,
        transform=ax.transAxes,
    )

    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _allocation_page(pdf: PdfPages, analysis: object) -> None:
    fig = _fig("1. Allocazione — Attuale vs MV vs Black-Litterman")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])

    tickers = getattr(analysis, "tickers", [])
    values = getattr(analysis, "values", {})
    total = getattr(analysis, "total_value", 1) or 1
    mv_w = getattr(getattr(analysis, "mean_variance", None), "weights", {})
    bl_w = getattr(getattr(analysis, "black_litterman", None), "weights", {})

    headers = ["Ticker", "Valore (€)", "Attuale %", "MV %", "BL %"]
    rows = []
    for t in tickers:
        v = values.get(t, 0)
        rows.append(
            [
                t,
                f"€ {v:,.0f}",
                f"{v / total * 100:.1f}%",
                f"{mv_w.get(t, 0) * 100:.1f}%",
                f"{bl_w.get(t, 0) * 100:.1f}%",
            ]
        )
    _table(ax, headers, rows, col_widths=[0.18, 0.20, 0.17, 0.17, 0.17])

    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _performance_page(pdf: PdfPages, analysis: object) -> None:
    fig = _fig("2. Performance attesa — blended (ETF + reddito fisso)")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])

    mv_b = getattr(analysis, "mean_variance_blend", None)
    bl_b = getattr(analysis, "black_litterman_blend", None)
    if mv_b is None or bl_b is None:
        ax.axis("off")
        pdf.savefig(fig, facecolor=_BG)
        plt.close(fig)
        return

    headers = ["Metrica", "Mean-Variance", "Black-Litterman"]
    rows = [
        [
            "Rendimento atteso",
            f"{mv_b.expected_return * 100:.2f}%",
            f"{bl_b.expected_return * 100:.2f}%",
        ],
        ["Volatilità attesa", f"{mv_b.expected_vol * 100:.2f}%", f"{bl_b.expected_vol * 100:.2f}%"],
        ["Sharpe ratio", f"{mv_b.sharpe:.3f}", f"{bl_b.sharpe:.3f}"],
    ]
    _table(ax, headers, rows, col_widths=[0.35, 0.30, 0.30])
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _risk_page(pdf: PdfPages, analysis: object) -> None:
    fig = _fig("3. Risk Decomposition — MCTR / PCTR")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])

    df = getattr(analysis, "risk_decomposition", None)
    port_vol = getattr(analysis, "portfolio_vol", 0)
    if df is None or df.empty:
        ax.axis("off")
        pdf.savefig(fig, facecolor=_BG)
        plt.close(fig)
        return

    headers = ["Ticker", "PCTR", "MCTR", "ACTR"]
    rows = []
    for _, row in df.iterrows():
        rows.append(
            [
                str(row.get("ticker", row.name)),
                f"{row.get('PCTR', 0) * 100:.1f}%",
                f"{row.get('MCTR', 0) * 100:.2f}%",
                f"{row.get('ACTR', 0) * 100:.2f}%",
            ]
        )
    rows.append(["Portafoglio (tot.)", "100%", f"{port_vol * 100:.2f}%", "—"])
    _table(ax, headers, rows, col_widths=[0.28, 0.22, 0.22, 0.22])
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _stress_page(pdf: PdfPages, analysis: object) -> None:
    stress = getattr(analysis, "stress", None)
    if stress is None:
        return
    all_results = list(getattr(stress, "historical", [])) + list(getattr(stress, "parametric", []))
    all_results.sort(key=lambda x: x.loss_pct)

    fig = _fig("4. Stress Test — Scenari storici e parametrici")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    headers = ["Scenario", "Perdita %"]
    rows = [[r.name, f"{r.loss_pct * 100:.1f}%"] for r in all_results[:15]]
    _table(ax, headers, rows, col_widths=[0.60, 0.35])
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _montecarlo_page(pdf: PdfPages, analysis: object) -> None:
    mc = getattr(analysis, "monte_carlo", None)
    if mc is None:
        return
    summaries = getattr(mc, "summaries", {})
    params = getattr(mc, "parameters", None)
    horizon = getattr(params, "horizon_years", 10)

    fig = _fig(f"5. Monte Carlo — Distribuzione valore finale a {horizon} anni")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    headers = ["Metodo", "P5", "Mediana", "P95", "CAGR mediano", "CVaR 5%"]
    rows = []
    for method, s in summaries.items():
        p = s.percentiles
        rows.append(
            [
                method,
                f"€ {p.get(5, 0):,.0f}",
                f"€ {p.get(50, 0):,.0f}",
                f"€ {p.get(95, 0):,.0f}",
                f"{s.cagr * 100:.2f}%",
                f"€ {s.cvar5:,.0f}",
            ]
        )
    _table(ax, headers, rows, col_widths=[0.18, 0.15, 0.17, 0.15, 0.17, 0.17])
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _currency_page(pdf: PdfPages, analysis: object) -> None:
    exposure = getattr(analysis, "currency_exposure", {})
    total = getattr(analysis, "total_value", 1) or 1
    if not exposure:
        return

    sorted_exp = sorted(exposure.items(), key=lambda x: -x[1])
    labels = [k for k, _ in sorted_exp]
    sizes = [v / total * 100 for _, v in sorted_exp]

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), facecolor=_BG)
    fig.suptitle("6. Esposizione Valutaria", color=_FG, fontsize=14, fontweight="bold")

    colors = [_ACCENT, _ACCENT2, _GREEN, _AMBER, _RED, "#06b6d4", "#f97316", "#84cc16", "#ec4899"]

    pie_ax = axes[0]
    pie_ax.set_facecolor(_CARD)
    wedges, texts, autotexts = pie_ax.pie(
        sizes,
        labels=labels,
        colors=colors[: len(labels)],
        autopct="%1.1f%%",
        startangle=90,
        textprops={"color": _FG, "fontsize": 9},
        wedgeprops={"edgecolor": _BG, "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_color(_FG)

    bar_ax = axes[1]
    bar_ax.set_facecolor(_CARD)
    bar_ax.barh(labels[::-1], sizes[::-1], color=colors[: len(labels)][::-1], edgecolor=_BG)
    bar_ax.set_xlabel("% portafoglio", color=_SUB)
    bar_ax.tick_params(colors=_FG)
    bar_ax.spines[:].set_color("#1e293b")
    bar_ax.set_facecolor(_CARD)
    for spine in bar_ax.spines.values():
        spine.set_edgecolor("#1e293b")
    bar_ax.tick_params(axis="y", colors=_FG)
    bar_ax.tick_params(axis="x", colors=_SUB)
    bar_ax.xaxis.label.set_color(_SUB)

    fig.tight_layout()
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


def _factors_page(pdf: PdfPages, analysis: object) -> None:
    factor_beta = getattr(analysis, "factor_beta", {})
    if not factor_beta:
        return

    fig = _fig("7. Factor Exposure — Beta ai fattori principali")
    ax = fig.add_axes([0.05, 0.05, 0.90, 0.85])
    headers = ["Fattore / Proxy", "Beta portafoglio"]
    rows = [[k, f"{v:.4f}"] for k, v in sorted(factor_beta.items(), key=lambda x: -abs(x[1]))]
    _table(ax, headers, rows, col_widths=[0.60, 0.35])
    pdf.savefig(fig, facecolor=_BG)
    plt.close(fig)


# ── public entry point ────────────────────────────────────────────────────────


def generate_pdf(analysis: object, output_path: Path) -> None:
    """Generate a portfolio analysis PDF at *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(output_path)) as pdf:
        _cover_page(pdf, analysis)
        _allocation_page(pdf, analysis)
        _performance_page(pdf, analysis)
        _risk_page(pdf, analysis)
        _stress_page(pdf, analysis)
        _montecarlo_page(pdf, analysis)
        _currency_page(pdf, analysis)
        _factors_page(pdf, analysis)

        meta = pdf.infodict()
        meta["Title"] = "Portfolio Analysis Report"
        meta["Author"] = "portfolio-analyzer"
        meta["Subject"] = "Allocation · Risk · Monte Carlo · Stress Test"
