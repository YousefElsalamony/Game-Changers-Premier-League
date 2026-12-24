"""Shared publication-grade Matplotlib styling for all Game Changers charts."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DPI = 300

PALETTE = {
    "navy": "#1B365D",
    "navy_soft": "#DCE6F1",
    "amber": "#D95F02",
    "amber_soft": "#FDEBD0",
    "teal": "#0F766E",
    "purple": "#5B4B8A",
    "crimson": "#C0392B",
    "slate": "#475569",
    "muted": "#64748B",
    "text": "#0F172A",
    "grid": "#E2E8F0",
    "spine": "#94A3B8",
    "shade": "#94A3B8",
    "diag_bg": "#F1F5F9",
}

SOURCE_TEXT = "Source: football-data.co.uk (Premier League 2015/16\u20132025/26)"


def apply_style() -> None:
    """Apply consistent high-resolution typography, colors, and clean axes."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "axes.unicode_minus": True,
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelcolor": PALETTE["text"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
    })


def fmt_signed(val: float, decimals: int = 2) -> str:
    """Format a signed number with explicit '+' and Unicode minus."""
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    if val > 0:
        return f"+{val:.{decimals}f}"
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}"
    return f"{0.0:.{decimals}f}"


def signed_tick_formatter(decimals: int = 0) -> FuncFormatter:
    """Axis tick formatter: + for positive, 0 for zero, Unicode minus for negative."""
    return FuncFormatter(lambda v, _: fmt_signed(float(v), decimals))


def add_direction_badges(
    ax,
    pos_label: str = "\u2191 Home win (> 0)",
    neg_label: str = "\u2193 Away win (< 0)",
    pos_xy: tuple[float, float] = (0.985, 0.96),
    neg_xy: tuple[float, float] = (0.985, 0.04),
    pos_ha: str = "right",
    neg_ha: str = "right",
) -> None:
    """Add unobtrusive badges clarifying positive vs negative difference regions."""
    ax.text(
        pos_xy[0], pos_xy[1], pos_label,
        transform=ax.transAxes, ha=pos_ha, va="top",
        fontsize=8.3, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PALETTE["navy_soft"], alpha=0.94),
        zorder=6,
    )
    ax.text(
        neg_xy[0], neg_xy[1], neg_label,
        transform=ax.transAxes, ha=neg_ha, va="bottom",
        fontsize=8.3, fontweight="bold", color=PALETTE["amber"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PALETTE["amber_soft"], alpha=0.94),
        zorder=6,
    )


def legend_above(ax, ncol: int = 2, y_offset: float = 1.015) -> None:
    """Place a clean horizontal legend above the axes area with crisp markers."""
    from matplotlib.collections import PathCollection

    leg = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, y_offset),
        ncol=ncol,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.6,
        fontsize=9.3,
    )
    for h_obj in leg.legend_handles:
        if isinstance(h_obj, PathCollection):
            h_obj.set_alpha(0.82)
            h_obj.set_sizes([32])


def finalize_layout(fig, title: str, subtitle: str | None, note: str, extra_top: float = 0.0) -> None:
    """Apply exact inch-based title, subtitle, footer, and tight_layout geometry."""
    h = float(fig.get_size_inches()[1])
    y_title = 1.0 - (0.12 / h)
    fig.suptitle(
        title, fontsize=14.2, fontweight="bold",
        color=PALETTE["text"], y=y_title, va="top",
    )
    if subtitle:
        y_sub = y_title - (0.28 / h)
        fig.text(
            0.5, y_sub, subtitle,
            ha="center", va="top", fontsize=9.8, color=PALETTE["muted"],
        )
        rect_top = y_sub - ((0.18 + extra_top) / h)
    else:
        rect_top = y_title - ((0.22 + extra_top) / h)

    y_foot = 0.10 / h
    fig.text(
        0.5, y_foot, f"{SOURCE_TEXT}  |  {note}",
        ha="center", va="bottom", fontsize=8.0, color=PALETTE["muted"],
    )
    rect_bottom = 0.28 / h
    fig.tight_layout(rect=[0.01, rect_bottom, 0.99, rect_top], pad=0.48)


def save_chart(fig, path) -> None:
    """Save chart at unified 300 DPI and release memory."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)
