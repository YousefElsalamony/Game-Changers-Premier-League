"""Slide-ready charts and distributions (Task 4: Hassan Nezar).

Outputs:
    results/figures/04_trend_goaldiff.png
    results/figures/04_goals_by_period.png
    results/figures/04_boxplot_goaldiff.png

Run from repository root:
    python src/04_visualization.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, PERIODS, load
from plot_style import (
    PALETTE,
    add_direction_badges,
    apply_style,
    finalize_layout,
    fmt_signed,
    legend_above,
    save_chart,
    signed_tick_formatter,
)


def main() -> None:
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    n_total = len(df)
    counts = df.groupby("Period").size().reindex(PERIODS)
    period_labels = [f"{p}\n(n = {counts[p]:,})" for p in PERIODS]

    # 1. Trend: 12-month centered rolling mean of GoalDiff with Closed Doors shaded.
    monthly = (
        df.set_index("Date").resample("ME")["GoalDiff"].mean().dropna()
        .rolling(12, center=True).mean().dropna()
    )
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    cd_start, cd_end = pd.Timestamp("2020-06-17"), pd.Timestamp("2021-05-23")
    ax.axvspan(
        cd_start, cd_end,
        color=PALETTE["shade"], alpha=0.22,
        label="Closed doors (Jun 2020\u2013May 2021)", zorder=1,
    )
    ax.axvline(cd_start, color=PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax.axvline(cd_end, color=PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax.axhline(
        0, color=PALETTE["slate"], linestyle="--", linewidth=1.0, alpha=0.85,
        label="Zero advantage (0.00)", zorder=2,
    )
    ax.plot(monthly.index, monthly.values, color=PALETTE["navy"], linewidth=2.4, label="12-month rolling mean", zorder=3)

    cd_slice = monthly.loc["2020-06-01":"2021-06-30"]
    if not cd_slice.empty:
        min_dt, min_val = cd_slice.idxmin(), float(cd_slice.min())
        ax.scatter([min_dt], [min_val], color=PALETTE["crimson"], edgecolor="white", s=58, linewidth=1.0, zorder=5)
        ax.annotate(
            f"Lowest: {fmt_signed(min_val, 2)}\n({min_dt.strftime('%b %Y')})",
            xy=(min_dt, min_val),
            xytext=(24, -18),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=PALETTE["crimson"], lw=0.95),
            zorder=6,
        )

    y_min = min(float(monthly.min()) - 0.17, -0.15)
    y_max = max(float(monthly.max()) + 0.18, 0.58)
    ax.set_ylim(y_min, y_max)
    top_tick = np.floor(y_max * 10) / 10.0
    ax.set_yticks(np.round(np.arange(-0.10, top_tick + 0.001, 0.10), 2))
    ax.yaxis.set_major_formatter(signed_tick_formatter(2))
    ax.margins(x=0.04)
    add_direction_badges(
        ax,
        pos_label="\u2191 Home advantage (> 0)",
        neg_label="\u2193 Away advantage (< 0)",
    )

    cd_mid = cd_start + (cd_end - cd_start) / 2
    ax.text(
        cd_mid, 0.94, "Closed\nDoors",
        transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=8.6, fontweight="bold", color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.78),
    )

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.set_ylabel("Mean goal difference (Home \u2212 Away)")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    legend_above(ax, ncol=3)
    finalize_layout(
        fig,
        "Home Advantage Over Time",
        "12-month centered rolling mean of monthly GoalDiff (Home \u2212 Away), 2015/16\u20132025/26",
        f"Descriptive rolling trend  |  n = {n_total:,} matches",
        extra_top=0.10,
    )
    save_chart(fig, FIG / "04_trend_goaldiff.png")

    # 2. Bar chart: mean home and away goals per period with Delta badges.
    goals = df.groupby("Period")[["FTHG", "FTAG"]].mean().reindex(PERIODS)
    x = np.arange(len(PERIODS))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    bars_h = ax.bar(
        x - width / 2, goals["FTHG"], width,
        color=PALETTE["navy"], edgecolor="white", linewidth=0.8, label="Home goals",
    )
    bars_a = ax.bar(
        x + width / 2, goals["FTAG"], width,
        color=PALETTE["amber"], edgecolor="white", linewidth=0.8, label="Away goals",
    )
    ax.bar_label(bars_h, fmt="%.2f", padding=4, fontsize=10.2, fontweight="bold", color=PALETTE["navy"])
    ax.bar_label(bars_a, fmt="%.2f", padding=4, fontsize=10.2, fontweight="bold", color=PALETTE["amber"])

    for i, period in enumerate(PERIODS):
        h_val = float(goals.loc[period, "FTHG"])
        a_val = float(goals.loc[period, "FTAG"])
        gap = h_val - a_val
        ax.text(
            i, max(h_val, a_val) + 0.27, f"\u0394 = {fmt_signed(gap, 2)}",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["grid"], edgecolor="none", alpha=0.88),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(period_labels, rotation=0, ha="center")
    ax.set_ylim(0, 2.15)
    ax.set_yticks(np.arange(0.0, 2.01, 0.25))
    ax.set_ylabel("Mean goals per match")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    legend_above(ax, ncol=2)
    finalize_layout(
        fig,
        "Mean Home and Away Goals by Period",
        "Average full-time goals per match with home advantage gap (\u0394 = Home \u2212 Away)",
        f"Period comparison  |  n = {n_total:,} matches",
        extra_top=0.10,
    )
    save_chart(fig, FIG / "04_goals_by_period.png")

    # 3. Boxplot: goal difference distribution by period with clear signed interpretation.
    data = [df[df["Period"] == p]["GoalDiff"].to_numpy() for p in PERIODS]
    all_zero_med = all(float(np.median(arr)) == 0.0 for arr in data)
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    ax.axhline(0, color=PALETTE["slate"], linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)
    bp = ax.boxplot(
        data,
        tick_labels=period_labels,
        widths=0.42,
        patch_artist=True,
        showmeans=True,
        medianprops=dict(color=PALETTE["text"], linewidth=2.1),
        whiskerprops=dict(color=PALETTE["slate"], linewidth=1.2),
        capprops=dict(color=PALETTE["slate"], linewidth=1.2),
        flierprops=dict(
            marker="o", markersize=3.8,
            markerfacecolor=PALETTE["muted"], markeredgecolor="none", alpha=0.35,
        ),
        meanprops=dict(
            marker="D", markersize=6.8,
            markerfacecolor=PALETTE["crimson"], markeredgecolor="white", markeredgewidth=0.9, zorder=5,
        ),
    )
    for patch, period in zip(bp["boxes"], PERIODS):
        if period == "Closed Doors":
            patch.set(facecolor=PALETTE["amber_soft"], edgecolor=PALETTE["amber"], linewidth=1.5)
        else:
            patch.set(facecolor=PALETTE["navy_soft"], edgecolor=PALETTE["navy"], linewidth=1.4)

    for i, arr in enumerate(data, start=1):
        m = float(arr.mean())
        ax.annotate(
            f"Mean: {fmt_signed(m, 2)}",
            xy=(i, m),
            xytext=(i + 0.27, m + 0.85),
            ha="left", va="center",
            fontsize=8.7, fontweight="bold", color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=PALETTE["crimson"], lw=0.85, shrinkA=0, shrinkB=4),
            zorder=6,
        )

    ax.set_xlim(0.48, 3.98)
    gd_abs = int(max(abs(df["GoalDiff"].min()), abs(df["GoalDiff"].max())))
    tick_cap = int(np.ceil(gd_abs / 2) * 2)
    ax.set_ylim(-gd_abs - 1.1, gd_abs + 1.1)
    ax.set_yticks(np.arange(-tick_cap, tick_cap + 1, 2))
    ax.yaxis.set_major_formatter(signed_tick_formatter(0))
    add_direction_badges(
        ax,
        pos_label="\u2191 Home win\n(Home > Away)",
        neg_label="\u2193 Away win\n(Away > Home)",
        pos_xy=(0.985, 0.96),
        neg_xy=(0.985, 0.04),
    )
    ax.text(
        0.985, 0.0, "0 = Draw",
        transform=ax.get_yaxis_transform(),
        ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=4,
    )

    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.set_ylabel("Goal difference (Home \u2212 Away)")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    med_label = "Median (0 = Draw in all periods)" if all_zero_med else "Median"
    ax.legend(
        [bp["medians"][0], bp["means"][0]],
        [med_label, "Mean"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=2,
        frameon=False,
    )
    finalize_layout(
        fig,
        "Goal Difference Distribution by Period",
        f"Median, IQR, whiskers, outliers, and means across {n_total:,} matches (+ Home win, 0 Draw, \u2212 Away win)",
        "Distribution  |  Highlighted box: Closed Doors period",
        extra_top=0.10,
    )
    save_chart(fig, FIG / "04_boxplot_goaldiff.png")

    print("Saved 3 publication-grade charts (300 DPI) to results/figures/")


if __name__ == "__main__":
    main()
