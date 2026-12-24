# Task 4 - charts
# Run: python src/04_visualization.py
# Saves the PNGs to results/figures/
import matplotlib

matplotlib.use("Agg")  # save files only, no window needed
import matplotlib.pyplot as plt

from common import load, FIG, PERIODS


def main() -> None:
    df = load()

    # 1. Trend: mean goal difference per month (12-month rolling average),
    #    with the closed-doors period shaded.
    monthly = (
        df.set_index("Date").resample("ME")["GoalDiff"].mean().dropna()
        .rolling(12, center=True).mean().dropna()
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly.index, monthly.values)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvspan("2020-06-17", "2021-05-23",
               color="grey", alpha=0.25, label="Closed doors")
    ax.set_title("Home advantage over time (mean home goals - away goals)")
    ax.set_ylabel("Goal difference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "04_trend_goaldiff.png")
    plt.close(fig)

    # 2. Bar chart: mean home and away goals in each period.
    goals = df.groupby("Period")[["FTHG", "FTAG"]].mean().reindex(PERIODS)
    ax = goals.plot(kind="bar", figsize=(9, 4.5))
    ax.set_title("Mean home and away goals by period")
    ax.set_ylabel("Goals per match")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.9)  # headroom so the legend/value labels don't cover the bars
    ax.legend(["Home goals", "Away goals"], loc="upper left")
    for bars in ax.containers:  # write the value on top of each bar
        ax.bar_label(bars, fmt="%.2f", padding=3)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.figure.tight_layout()
    ax.figure.savefig(FIG / "04_goals_by_period.png")
    plt.close(ax.figure)

    # 3. Boxplot: goal difference distribution in each period.
    data = [df[df["Period"] == period]["GoalDiff"] for period in PERIODS]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, tick_labels=PERIODS)
    ax.set_title("Goal difference by period")
    ax.set_ylabel("Home goals - away goals")
    fig.tight_layout()
    fig.savefig(FIG / "04_boxplot_goaldiff.png")
    plt.close(fig)

    print("Saved 3 charts to results/figures/")


if __name__ == "__main__":
    main()
