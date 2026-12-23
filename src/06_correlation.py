"""Correlation analysis and scatter plots (Task 6: Youssef Mohamed).

Outputs:
    results/tables/correlations_with_goaldiff.csv
    results/figures/06_*.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import load, shots_ok, FIG, TAB, PERIODS

ALPHA = 0.05

# 1. Load cleaned dataset and keep only valid shot rows
df = shots_ok(load())
print(f"Loaded valid matches -> shape: {df.shape}")

col_lookup = {c.strip().lower(): c for c in df.columns}


def resolve_col(name: str):
    if name in df.columns:
        return name
    return col_lookup.get(name.strip().lower())


def interpret_strength(r: float) -> str:
    mag = abs(r)
    if mag < 0.10:
        return "negligible"
    if mag < 0.30:
        return "weak"
    if mag < 0.50:
        return "moderate"
    if mag < 0.70:
        return "strong"
    return "very_strong"


# 2. Compute home-minus-away differences for core match stats
diff_specs = [
    ("GoalDiff", "FTHG", "FTAG", "Goal Difference (Home - Away)"),
    ("ShotsDiff", "HS", "AS", "Shots Difference (Home - Away)"),
    ("ShotsOnTargetDiff", "HST", "AST", "Shots on Target Difference (Home - Away)"),
    ("CornersDiff", "HC", "AC", "Corners Difference (Home - Away)"),
    ("FoulsDiff", "HF", "AF", "Fouls Difference (Home - Away)"),
    ("YellowDiff", "HY", "AY", "Yellow Cards Difference (Home - Away)"),
    ("RedDiff", "HR", "AR", "Red Cards Difference (Home - Away)"),
]

created_diffs = []
for out_name, home_key, away_key, _ in diff_specs:
    existing = resolve_col(out_name)
    if existing:
        df[existing] = pd.to_numeric(df[existing], errors="coerce")
        created_diffs.append(existing)
        continue
    h_col = resolve_col(home_key)
    a_col = resolve_col(away_key)
    if h_col and a_col:
        df[out_name] = pd.to_numeric(df[h_col], errors="coerce") - pd.to_numeric(df[a_col], errors="coerce")
        created_diffs.append(out_name)

goal_diff_col = resolve_col("GoalDiff")

# 3. Correlations with GoalDiff (home-minus-away differences + key pairs)
summary_rows = []
if goal_diff_col:
    diff_pairs = [
        ("ShotsDiff", "Shots Difference vs Goal Difference"),
        ("ShotsOnTargetDiff", "Shots on Target Difference vs Goal Difference"),
        ("CornersDiff", "Corners Difference vs Goal Difference"),
        ("FoulsDiff", "Fouls Difference vs Goal Difference"),
        ("YellowDiff", "Yellow Cards Difference vs Goal Difference"),
        ("RedDiff", "Red Cards Difference vs Goal Difference"),
    ]

    for x_key, title in diff_pairs:
        x_col = resolve_col(x_key)
        if not x_col:
            continue
        sub = df[[x_col, goal_diff_col]].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(sub)
        if n < 3 or sub[x_col].nunique() < 2 or sub[goal_diff_col].nunique() < 2:
            continue

        r, p_pearson = stats.pearsonr(sub[x_col], sub[goal_diff_col])
        rho, p_spearman = stats.spearmanr(sub[x_col], sub[goal_diff_col])

        summary_rows.append({
            "relation": title,
            "x": x_col,
            "y": goal_diff_col,
            "n": n,
            "pearson_r": round(float(r), 4),
            "pearson_p": float(p_pearson),
            "sig_pearson": bool(p_pearson < ALPHA),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(p_spearman),
            "sig_spearman": bool(p_spearman < ALPHA),
            "strength_pearson": interpret_strength(float(r)),
        })

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(sub[x_col], sub[goal_diff_col], alpha=0.30, s=14, color="#1f77b4", edgecolors="none")

        slope, intercept = np.polyfit(sub[x_col], sub[goal_diff_col], 1)
        x_line = np.linspace(sub[x_col].min(), sub[x_col].max(), 200)
        ax.plot(x_line, slope * x_line + intercept, color="#d62728", linewidth=2, label="Linear fit")

        ax.set_title(f"{title}\nPearson r={r:.3f} (p={p_pearson:.2e}), Spearman ρ={rho:.3f}, n={n}")
        ax.set_xlabel(f"{x_col} (Home - Away)")
        ax.set_ylabel("GoalDiff (FTHG - FTAG)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()

        fig.savefig(FIG / f"06_scatter_{x_col.lower()}_vs_goaldiff.png", dpi=220)
        plt.close(fig)

# Extra match-level scatter plots for presentation clarity
extra_pairs = [
    ("HST", "FTHG", "Home Shots on Target vs Home Goals", "HST", "FTHG"),
    ("AST", "FTAG", "Away Shots on Target vs Away Goals", "AST", "FTAG"),
    ("HF", "HY", "Home Fouls vs Home Yellow Cards", "HF", "HY"),
]
for x_key, y_key, title, xlabel, ylabel in extra_pairs:
    x_col = resolve_col(x_key)
    y_col = resolve_col(y_key)
    if not x_col or not y_col:
        continue
    sub = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 3:
        continue
    r, p_pearson = stats.pearsonr(sub[x_col], sub[y_col])
    rho, p_spearman = stats.spearmanr(sub[x_col], sub[y_col])

    summary_rows.append({
        "relation": title,
        "x": x_col,
        "y": y_col,
        "n": len(sub),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_pearson),
        "sig_pearson": bool(p_pearson < ALPHA),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_spearman),
        "sig_spearman": bool(p_spearman < ALPHA),
        "strength_pearson": interpret_strength(float(r)),
    })

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sub[x_col], sub[y_col], alpha=0.30, s=14, color="#2ca02c", edgecolors="none")
    slope, intercept = np.polyfit(sub[x_col], sub[y_col], 1)
    x_line = np.linspace(sub[x_col].min(), sub[x_col].max(), 200)
    ax.plot(x_line, slope * x_line + intercept, color="#d62728", linewidth=2, label="Linear fit")
    ax.set_title(f"{title}\nPearson r={r:.3f} (p={p_pearson:.2e}), Spearman ρ={rho:.3f}, n={len(sub)}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"06_scatter_{x_col.lower()}_vs_{y_col.lower()}.png", dpi=220)
    plt.close(fig)

# 4. Save required summary table
summary_df = pd.DataFrame(summary_rows)
out_csv = TAB / "correlations_with_goaldiff.csv"
summary_df.to_csv(out_csv, index=False)
print(f"Saved table -> {out_csv}")

# 5. Period-level check for ShotsOnTargetDiff vs GoalDiff
period_col = resolve_col("Period")
sot_diff_col = resolve_col("ShotsOnTargetDiff")
if period_col and goal_diff_col and sot_diff_col:
    period_rows = []
    for period in PERIODS:
        sub_p = df[df[period_col] == period][[sot_diff_col, goal_diff_col]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(sub_p) >= 3:
            r_p, p_p = stats.pearsonr(sub_p[sot_diff_col], sub_p[goal_diff_col])
            rho_p, sp_p = stats.spearmanr(sub_p[sot_diff_col], sub_p[goal_diff_col])
            period_rows.append({
                "period": period,
                "n": len(sub_p),
                "pearson_r": round(float(r_p), 4),
                "pearson_p": float(p_p),
                "spearman_rho": round(float(rho_p), 4),
                "spearman_p": float(sp_p),
            })
    if period_rows:
        pd.DataFrame(period_rows).to_csv(TAB / "06_goaldiff_corr_by_period.csv", index=False)

# 6. Heatmaps on differences
heat_cols = [c for c in created_diffs if c in df.columns]
if len(heat_cols) >= 2:
    num_df = df[heat_cols].apply(pd.to_numeric, errors="coerce")
    for method, label, fname in [
        ("pearson", "Pearson r", "06_heatmap_diffs_pearson.png"),
        ("spearman", "Spearman ρ", "06_heatmap_diffs_spearman.png"),
    ]:
        corr_matrix = num_df.corr(method=method)
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(corr_matrix.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(heat_cols)))
        ax.set_yticks(range(len(heat_cols)))
        ax.set_xticklabels(heat_cols, rotation=35, ha="right")
        ax.set_yticklabels(heat_cols)
        for i in range(len(heat_cols)):
            for j in range(len(heat_cols)):
                val = corr_matrix.iloc[i, j]
                color = "white" if abs(val) > 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(label)
        ax.set_title(f"Home - Away Differences Correlation ({label})")
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=220)
        plt.close(fig)

print(f"Saved figures -> {FIG}")
