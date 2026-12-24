"""Correlation analysis and scatter plots (Task 6: Youssef Mohamed).

Note: Correlation measures association strength and direction only;
it does NOT imply causation.

Outputs:
    results/tables/correlations_with_goaldiff.csv
    results/tables/06_goaldiff_corr_by_period.csv
    results/figures/06_*.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, FIG, PERIODS, TAB, load, shots_ok

RNG = np.random.default_rng(42)


def build_col_lookup(df: pd.DataFrame) -> dict[str, str]:
    return {c.strip().lower(): c for c in df.columns}


def resolve_col(df: pd.DataFrame, lookup: dict[str, str], name: str) -> str | None:
    if name in df.columns:
        return name
    return lookup.get(name.strip().lower())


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


def ensure_totals_and_diffs(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure match totals and Home - Away difference columns exist."""
    out = df.copy()
    lookup = build_col_lookup(out)

    # Totals (used for fouls/yellows scatter plots when available)
    total_specs = [
        ("TotalFouls", "HF", "AF"),
        ("TotalYellow", "HY", "AY"),
    ]
    for out_name, h_key, a_key in total_specs:
        existing = resolve_col(out, lookup, out_name)
        if existing:
            out[existing] = pd.to_numeric(out[existing], errors="coerce")
            continue
        h_col = resolve_col(out, lookup, h_key)
        a_col = resolve_col(out, lookup, a_key)
        if h_col and a_col:
            out[out_name] = pd.to_numeric(out[h_col], errors="coerce") + pd.to_numeric(out[a_col], errors="coerce")

    # Home - Away differences
    diff_specs = [
        ("GoalDiff", "FTHG", "FTAG"),
        ("ShotsDiff", "HS", "AS"),
        ("ShotsOnTargetDiff", "HST", "AST"),
        ("CornersDiff", "HC", "AC"),
        ("FoulsDiff", "HF", "AF"),
        ("YellowDiff", "HY", "AY"),
        ("RedDiff", "HR", "AR"),
    ]
    lookup = build_col_lookup(out)
    for out_name, h_key, a_key in diff_specs:
        existing = resolve_col(out, lookup, out_name)
        if existing:
            out[existing] = pd.to_numeric(out[existing], errors="coerce")
            continue
        h_col = resolve_col(out, lookup, h_key)
        a_col = resolve_col(out, lookup, a_key)
        if h_col and a_col:
            out[out_name] = pd.to_numeric(out[h_col], errors="coerce") - pd.to_numeric(out[a_col], errors="coerce")

    return out


def compute_pair_stats(df: pd.DataFrame, x_col: str, y_col: str) -> dict | None:
    sub = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    if n < 3 or sub[x_col].nunique() < 2 or sub[y_col].nunique() < 2:
        return None

    r, p_pearson = stats.pearsonr(sub[x_col], sub[y_col])
    rho, p_spearman = stats.spearmanr(sub[x_col], sub[y_col])
    return {
        "n": n,
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_pearson),
        "sig_pearson": bool(p_pearson < ALPHA),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_spearman),
        "sig_spearman": bool(p_spearman < ALPHA),
        "strength_pearson": interpret_strength(float(r)),
        "_sub": sub,
    }


def save_scatter(
    df: pd.DataFrame,
    x_key: str,
    y_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    color: str = "#1f77b4",
    jitter_x: float = 0.0,
    jitter_y: float = 0.0,
    alpha: float = 0.22,
) -> dict | None:
    lookup = build_col_lookup(df)
    x_col = resolve_col(df, lookup, x_key)
    y_col = resolve_col(df, lookup, y_key)
    if not x_col or not y_col:
        return None

    st = compute_pair_stats(df, x_col, y_col)
    if st is None:
        return None

    sub = st.pop("_sub")
    x_raw = sub[x_col].to_numpy(dtype=float)
    y_raw = sub[y_col].to_numpy(dtype=float)
    n = st["n"]
    r = st["pearson_r"]
    p_pearson = st["pearson_p"]
    rho = st["spearman_rho"]

    x_plot = x_raw + (RNG.normal(0.0, jitter_x, size=n) if jitter_x > 0 else 0.0)
    y_plot = y_raw + (RNG.normal(0.0, jitter_y, size=n) if jitter_y > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_plot, y_plot, alpha=alpha, s=14, color=color, edgecolors="none")

    slope, intercept = np.polyfit(x_raw, y_raw, 1)
    x_line = np.linspace(x_raw.min(), x_raw.max(), 200)
    ax.plot(x_line, slope * x_line + intercept, color="#d62728", linewidth=2, label="Linear fit")

    ax.set_title(
        f"{title}\nPearson r={r:.3f} (p={p_pearson:.2e}), Spearman ρ={rho:.3f}, n={n} | Assoc. ≠ causation"
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=220)
    plt.close(fig)

    return {
        "relation": title,
        "x": x_col,
        "y": y_col,
        **st,
    }


def save_heatmap(df: pd.DataFrame, cols: list[str], method: str, label: str, title: str, filename: str) -> None:
    lookup = build_col_lookup(df)
    resolved = [c for key in cols if (c := resolve_col(df, lookup, key)) is not None]
    if len(resolved) < 2:
        return

    num_df = df[resolved].apply(pd.to_numeric, errors="coerce")
    corr_matrix = num_df.corr(method=method)

    n = len(resolved)
    figsize = (9, 7) if n <= 8 else (11.5, 9.5)
    fontsize = 8.0 if n <= 8 else 6.8

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(corr_matrix.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(resolved, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(resolved, fontsize=8.5)

    for i in range(n):
        for j in range(n):
            val = corr_matrix.iloc[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=fontsize)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(label)
    ax.set_title(f"{title} ({label})\nNote: Correlation does not imply causation")
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=220)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    df_all = ensure_totals_and_diffs(load())
    df_shots = ensure_totals_and_diffs(shots_ok(load()))
    print(f"Loaded all matches -> shape: {df_all.shape} | valid shots_ok -> shape: {df_shots.shape}")

    summary_rows: list[dict] = []

    # 1. Scatter Plots (no Total Shots vs SOT, no Away Shots vs Away Goals)
    scatter_specs = [
        (df_shots, "HST", "FTHG", "Home Shots on Target vs Home Goals", "HST", "FTHG", "06_scatter_hst_vs_fthg.png", "#2ca02c", 0.12, 0.12, 0.22),
        (df_shots, "AST", "FTAG", "Away Shots on Target vs Away Goals", "AST", "FTAG", "06_scatter_ast_vs_ftag.png", "#2ca02c", 0.12, 0.12, 0.22),
        (df_shots, "ShotsOnTargetDiff", "GoalDiff", "Shots on Target Difference vs Goal Difference", "ShotsOnTargetDiff (HST - AST)", "GoalDiff (FTHG - FTAG)", "06_scatter_shotsontargetdiff_vs_goaldiff.png", "#1f77b4", 0.12, 0.12, 0.22),
        (df_all, "CornersDiff", "GoalDiff", "Corners Difference vs Goal Difference", "CornersDiff (HC - AC)", "GoalDiff (FTHG - FTAG)", "06_scatter_cornersdiff_vs_goaldiff.png", "#1f77b4", 0.12, 0.12, 0.22),
        (df_all, "TotalFouls", "TotalYellow", "Total Fouls vs Total Yellow Cards", "TotalFouls", "TotalYellow", "06_scatter_totalfouls_vs_totalyellow.png", "#9467bd", 0.12, 0.12, 0.22),
        (df_all, "HF", "HY", "Home Fouls vs Home Yellow Cards", "HF", "HY", "06_scatter_hf_vs_hy.png", "#9467bd", 0.12, 0.12, 0.22),
        (df_all, "AF", "AY", "Away Fouls vs Away Yellow Cards", "AF", "AY", "06_scatter_af_vs_ay.png", "#9467bd", 0.12, 0.12, 0.22),
        (df_all, "FTHG", "FTAG", "Home Goals vs Away Goals", "FTHG", "FTAG", "06_scatter_fthg_vs_ftag.png", "#ff7f0e", 0.14, 0.14, 0.18),
    ]

    for data, x_key, y_key, title, xlabel, ylabel, fname, color, jx, jy, alpha in scatter_specs:
        row = save_scatter(
            data, x_key, y_key, title, xlabel, ylabel, fname,
            color=color, jitter_x=jx, jitter_y=jy, alpha=alpha,
        )
        if row:
            summary_rows.append(row)

    # Also log remaining GoalDiff difference pairs in the summary table
    lookup_shots = build_col_lookup(df_shots)
    lookup_all = build_col_lookup(df_all)
    logged_pairs = {(r["x"], r["y"]) for r in summary_rows}
    extra_diff_specs = [
        (df_shots, "ShotsDiff", "GoalDiff", "Shots Difference vs Goal Difference"),
        (df_all, "FoulsDiff", "GoalDiff", "Fouls Difference vs Goal Difference"),
        (df_all, "YellowDiff", "GoalDiff", "Yellow Cards Difference vs Goal Difference"),
        (df_all, "RedDiff", "GoalDiff", "Red Cards Difference vs Goal Difference"),
    ]
    for data, x_key, y_key, title in extra_diff_specs:
        lk = lookup_shots if data is df_shots else lookup_all
        x_col = resolve_col(data, lk, x_key)
        y_col = resolve_col(data, lk, y_key)
        if not x_col or not y_col or (x_col, y_col) in logged_pairs:
            continue
        st = compute_pair_stats(data, x_col, y_col)
        if st:
            st.pop("_sub")
            summary_rows.append({"relation": title, "x": x_col, "y": y_col, **st})

    # 2. Save summary table
    out_csv = TAB / "correlations_with_goaldiff.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"Saved table -> {out_csv}")

    # 3. Period-level check for ShotsOnTargetDiff vs GoalDiff
    period_col = resolve_col(df_shots, lookup_shots, "Period")
    goal_diff_col = resolve_col(df_shots, lookup_shots, "GoalDiff")
    sot_diff_col = resolve_col(df_shots, lookup_shots, "ShotsOnTargetDiff")
    if period_col and goal_diff_col and sot_diff_col:
        period_rows = []
        for period in PERIODS:
            sub_p = df_shots[df_shots[period_col] == period]
            st = compute_pair_stats(sub_p, sot_diff_col, goal_diff_col)
            if st:
                st.pop("_sub")
                period_rows.append({"period": period, **st})
        if period_rows:
            pd.DataFrame(period_rows).to_csv(TAB / "06_goaldiff_corr_by_period.csv", index=False)

    # 4. Heatmaps (Core match stats + Home-Away differences, Pearson & Spearman)
    core_cols = [
        "FTHG", "FTAG", "GoalDiff",
        "HS", "AS", "HST", "AST",
        "HF", "AF", "HC", "AC",
        "HY", "AY", "HR", "AR",
    ]
    diff_cols = [
        "GoalDiff", "ShotsDiff", "ShotsOnTargetDiff",
        "CornersDiff", "FoulsDiff", "YellowDiff", "RedDiff",
    ]

    for method, label in [("pearson", "Pearson r"), ("spearman", "Spearman ρ")]:
        save_heatmap(df_shots, core_cols, method, label, "Core Match Stats Correlation", f"06_heatmap_core_{method}.png")
        save_heatmap(df_shots, diff_cols, method, label, "Home - Away Differences Correlation", f"06_heatmap_diffs_{method}.png")

    print(f"Saved figures -> {FIG}")


if __name__ == "__main__":
    main()
