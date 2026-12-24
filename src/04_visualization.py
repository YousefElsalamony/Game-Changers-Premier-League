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
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from common import FIG, PERIODS, load
from plot_style import PALETTE, apply_style, finalize_layout, legend_above, save_chart


def main() -> None:
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    counts = df.groupby("Period").size().reindex(PERIODS)
    period_labels = [f"{p}\n(n = {counts[p]:,})" for p in PERIODS]

    # 1. Trend: 12-month centered rolling mean of GoalDiff with Closed Doors shaded.
    monthly = (
        df.set_index("Date").resample("ME")["GoalDiff"].mean().dropna()
        .rolling(12, center=True).mean().dropna()
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cd_start, cd_end = pd.Timestamp("2020-06-17"), pd.Timestamp("2021-05-23")
    ax.axvspan(
        cd_start, cd_end,
        color=PALETTE["shade"], alpha=0.22,
        label="Closed doors (Jun 2020\u2013May 2021)", zorder=1,
    )
    ax.axvline(cd_start, color=PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax.axvline(cd_end, color=PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax.axhline(0, color=PALETTE["slate"], linestyle="--", linewidth=1.0, alpha=0.85, label="Zero advantage (0.00)", zorder=2)
    ax.plot(monthly.index, monthly.values, color=PALETTE["navy"], linewidth=2.4, label="12-month rolling mean", zorder=3)

    cd_slice = monthly.loc["2020-06-01":"2021-06-30"]
    if not cd_slice.empty:
        min_dt, min_val = cd_slice.idxmin(), float(cd_slice.min())
        ax.scatter([min_dt], [min_val], color=PALETTE["crimson"], edgecolor="white", s=58, linewidth=1.0, zorder=5)
        ax.annotate(
            f"Lowest: {min_val:+.2f}\n({min_dt.strftime('%b %Y')})",
            xy=(min_dt, min_val),
            xytext=(18, -28),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.94),
            arrowprops=dict(arrowstyle="-", color=PALETTE["crimson"], lw=0.9),
            zorder=6,
        )

    y_min = min(float(monthly.min()) - 0.14, -0.09)
    y_max = max(float(monthly.max()) + 0.18, 0.56)
    ax.set_ylim(y_min, y_max)
    cd_mid = cd_start + (cd_end - cd_start) / 2
    ax.text(
        cd_mid, 0.94, "Closed\nDoors",
        transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=8.6, fontweight="bold", color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.72),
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
        "Task 4: Trend  |  Descriptive view (association \u2260 causation)",
    )
    save_chart(fig, FIG / "04_trend_goaldiff.png")

    # 2. Bar chart: mean home and away goals per period with spacious Delta badges.
    goals = df.groupby("Period")[["FTHG", "FTAG"]].mean().reindex(PERIODS)
    x = np.arange(len(PERIODS))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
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
            i, max(h_val, a_val) + 0.27, f"\u0394 = {gap:+.2f}",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["text"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["grid"], edgecolor="none", alpha=0.88),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(period_labels, rotation=0, ha="center")
    ax.set_ylim(0, 2.12)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_ylabel("Mean goals per match")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    legend_above(ax, ncol=2)
    finalize_layout(
        fig,
        "Mean Home and Away Goals by Period",
        "Average full-time goals per match with home advantage gap (\u0394 = Home \u2212 Away)",
        "Task 4: Period comparison  |  n = 4,180 matches",
    )
    save_chart(fig, FIG / "04_goals_by_period.png")

    # 3. Boxplot: goal difference distribution by period with non-overlapping mean pills.
    data = [df[df["Period"] == p]["GoalDiff"].to_numpy() for p in PERIODS]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.axhline(0, color=PALETTE["slate"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    bp = ax.boxplot(
        data,
        tick_labels=period_labels,
        widths=0.44,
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
        ax.text(
            i + 0.27, m, f"Mean: {m:+.2f}",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.94),
            zorder=6,
        )

    ax.set_xlim(0.52, 3.74)
    ax.set_ylim(int(df["GoalDiff"].min()) - 0.9, int(df["GoalDiff"].max()) + 0.9)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.set_ylabel("Goal difference (Home \u2212 Away)")
    ax.set_xlabel("")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)
    ax.legend(
        [bp["medians"][0], bp["means"][0]],
        ["Median (0.00 in all periods)", "Mean"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=2,
        frameon=False,
    )
    finalize_layout(
        fig,
        "Goal Difference Distribution by Period",
        "Median, IQR, whiskers, outliers, and period means across 4,180 Premier League matches",
        "Task 4: Distribution  |  Highlighted box: Closed Doors period",
    )
    save_chart(fig, FIG / "04_boxplot_goaldiff.png")

    print("Saved 3 publication-grade charts (300 DPI) to results/figures/")


if __name__ == "__main__":
    main()
