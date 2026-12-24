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
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, FIG, PERIODS, TAB, load, shots_ok
from plot_style import PALETTE, apply_style, finalize_layout, legend_above, save_chart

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

    for out_name, h_key, a_key in [("TotalFouls", "HF", "AF"), ("TotalYellow", "HY", "AY")]:
        existing = resolve_col(out, lookup, out_name)
        if existing:
            out[existing] = pd.to_numeric(out[existing], errors="coerce")
            continue
        h_col = resolve_col(out, lookup, h_key)
        a_col = resolve_col(out, lookup, a_key)
        if h_col and a_col:
            out[out_name] = pd.to_numeric(out[h_col], errors="coerce") + pd.to_numeric(out[a_col], errors="coerce")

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


def format_p(p_val: float) -> str:
    return "p < 1e-300" if p_val == 0.0 else f"p = {p_val:.2e}"


def save_scatter(
    df: pd.DataFrame,
    x_key: str,
    y_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    color: str = PALETTE["navy"],
    jitter_x: float = 0.0,
    jitter_y: float = 0.0,
    alpha: float = 0.24,
    zero_lines: bool = False,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    x_step: int | None = None,
    y_step: int | None = None,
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

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    if zero_lines:
        ax.axhline(0, color=PALETTE["slate"], linestyle=":", linewidth=0.95, alpha=0.65, zorder=1)
        ax.axvline(0, color=PALETTE["slate"], linestyle=":", linewidth=0.95, alpha=0.65, zorder=1)

    ax.scatter(
        x_plot, y_plot,
        alpha=alpha, s=16, color=color, edgecolors="none",
        label=f"Matches (n = {n:,}, slight jitter)", zorder=2,
    )

    slope, intercept = np.polyfit(x_raw, y_raw, 1)
    x_line = np.linspace(x_raw.min(), x_raw.max(), 240)
    y_line = slope * x_line + intercept

    resid = y_raw - (slope * x_raw + intercept)
    s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
    x_mean = x_raw.mean()
    s_xx = np.sum((x_raw - x_mean) ** 2)
    t_crit = stats.t.ppf(0.975, df=n - 2)
    ci_band = t_crit * s_err * np.sqrt(1.0 / n + ((x_line - x_mean) ** 2) / s_xx)

    ax.fill_between(
        x_line, y_line - ci_band, y_line + ci_band,
        color=PALETTE["crimson"], alpha=0.18, linewidth=0, zorder=3,
    )
    ax.plot(
        x_line, y_line,
        color=PALETTE["crimson"], linewidth=2.2,
        label=f"Linear fit (slope = {slope:+.2f}".replace("-", "\u2212") + ", 95% CI)", zorder=4,
    )

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if x_step is not None:
        ax.xaxis.set_major_locator(MultipleLocator(x_step))
    if y_step is not None:
        ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.7, color=PALETTE["grid"], alpha=0.9)
    legend_above(ax, ncol=2)
    r_str = f"{r:.3f}".replace("-", "\u2212")
    rho_str = f"{rho:.3f}".replace("-", "\u2212")
    finalize_layout(
        fig,
        title,
        f"Pearson r = {r_str} ({format_p(p_pearson)})  \u00b7  Spearman \u03c1 = {rho_str}  \u00b7  n = {n:,}",
        "Task 6: Correlation  |  Association does not imply causation",
    )
    save_chart(fig, FIG / filename)

    return {
        "relation": title,
        "x": x_col,
        "y": y_col,
        **st,
    }


def save_heatmap(
    df: pd.DataFrame,
    cols: list[str],
    method: str,
    label: str,
    title: str,
    subtitle: str,
    filename: str,
) -> None:
    lookup = build_col_lookup(df)
    resolved = [c for key in cols if (c := resolve_col(df, lookup, key)) is not None]
    if len(resolved) < 2:
        return

    num_df = df[resolved].apply(pd.to_numeric, errors="coerce")
    corr_matrix = num_df.corr(method=method)
    values = corr_matrix.values
    n = len(resolved)

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    masked_vals = np.ma.array(values, mask=mask)

    is_small = n <= 8
    figsize = (8.8, 7.1) if is_small else (11.6, 9.6)
    cell_fs = 10.4 if is_small else 8.3
    tick_fs = 10.0 if is_small else 9.3
    rot = 30 if is_small else 40

    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(masked_vals, vmin=-1, vmax=1, cmap=cmap, interpolation="nearest")

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=6)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(resolved, rotation=rot, ha="right", rotation_mode="anchor", fontsize=tick_fs, color=PALETTE["text"])
    ax.set_yticklabels(resolved, va="center", fontsize=tick_fs, color=PALETTE["text"])

    for i in range(n):
        for j in range(n):
            if mask[i, j]:
                continue
            val = float(values[i, j])
            if abs(val) < 0.005:
                val = 0.0
            text_color = "white" if abs(val) >= 0.52 else PALETTE["text"]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center", color=text_color,
                fontsize=cell_fs, fontweight="bold" if (i != j and abs(val) >= 0.30) else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03, aspect=28)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.ax.tick_params(labelsize=9.0, color=PALETTE["slate"])
    cbar.outline.set_visible(False)
    cbar.set_label(label, fontsize=10.2, color=PALETTE["text"], labelpad=10)

    finalize_layout(
        fig,
        f"{title} ({label})",
        subtitle,
        "Task 6: Correlation matrix  |  Association does not imply causation",
    )
    save_chart(fig, FIG / filename)


def main() -> None:
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    df_all = ensure_totals_and_diffs(load())
    df_shots = ensure_totals_and_diffs(shots_ok(load()))
    print(f"Loaded all matches -> shape: {df_all.shape} | valid shots_ok -> shape: {df_shots.shape}")

    summary_rows: list[dict] = []

    scatter_specs = [
        (df_shots, "HST", "FTHG", "Home Shots on Target vs Home Goals", "Home Shots on Target (HST)", "Full-Time Home Goals (FTHG)", "06_scatter_hst_vs_fthg.png", PALETTE["teal"], 0.12, 0.12, 0.24, False, (-0.7, 17.8), (-0.7, 9.7), 2, 2),
        (df_shots, "AST", "FTAG", "Away Shots on Target vs Away Goals", "Away Shots on Target (AST)", "Full-Time Away Goals (FTAG)", "06_scatter_ast_vs_ftag.png", PALETTE["teal"], 0.12, 0.12, 0.24, False, (-0.7, 17.8), (-0.7, 9.7), 2, 2),
        (df_shots, "ShotsOnTargetDiff", "GoalDiff", "Shots on Target Diff vs Goal Difference", "Shots on Target Diff (HST \u2212 AST)", "Goal Difference (FTHG \u2212 FTAG)", "06_scatter_shotsontargetdiff_vs_goaldiff.png", PALETTE["navy"], 0.12, 0.12, 0.24, True, None, (-9.7, 9.7), 5, 2),
        (df_all, "CornersDiff", "GoalDiff", "Corners Difference vs Goal Difference", "Corners Difference (HC \u2212 AC)", "Goal Difference (FTHG \u2212 FTAG)", "06_scatter_cornersdiff_vs_goaldiff.png", PALETTE["navy"], 0.12, 0.12, 0.24, True, None, (-9.7, 9.7), 5, 2),
        (df_all, "TotalFouls", "TotalYellow", "Total Fouls vs Total Yellow Cards", "Total Fouls (HF + AF)", "Total Yellow Cards (HY + AY)", "06_scatter_totalfouls_vs_totalyellow.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, None, None, 5, 2),
        (df_all, "HF", "HY", "Home Fouls vs Home Yellow Cards", "Home Fouls Committed (HF)", "Home Yellow Cards (HY)", "06_scatter_hf_vs_hy.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, (-0.9, 27.0), (-0.7, 9.7), 5, 2),
        (df_all, "AF", "AY", "Away Fouls vs Away Yellow Cards", "Away Fouls Committed (AF)", "Away Yellow Cards (AY)", "06_scatter_af_vs_ay.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, (-0.9, 27.0), (-0.7, 9.7), 5, 2),
        (df_all, "FTHG", "FTAG", "Home Goals vs Away Goals", "Full-Time Home Goals (FTHG)", "Full-Time Away Goals (FTAG)", "06_scatter_fthg_vs_ftag.png", PALETTE["amber"], 0.14, 0.14, 0.20, False, (-0.7, 9.7), (-0.7, 9.7), 2, 2),
    ]

    for data, x_key, y_key, title, xlabel, ylabel, fname, color, jx, jy, alpha, zlines, xlim, ylim, xs, ys in scatter_specs:
        row = save_scatter(
            data, x_key, y_key, title, xlabel, ylabel, fname,
            color=color, jitter_x=jx, jitter_y=jy, alpha=alpha, zero_lines=zlines,
            xlim=xlim, ylim=ylim, x_step=xs, y_step=ys,
        )
        if row:
            summary_rows.append(row)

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

    out_csv = TAB / "correlations_with_goaldiff.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"Saved table -> {out_csv}")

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

    for method, label in [("pearson", "Pearson r"), ("spearman", "Spearman \u03c1")]:
        save_heatmap(
            df_shots, core_cols, method, label,
            "Core Match Stats Correlation",
            "Lower triangle shown to remove duplicates  \u00b7  n = 4,179 (valid shot records)",
            f"06_heatmap_core_{method}.png",
        )
        save_heatmap(
            df_shots, diff_cols, method, label,
            "Home \u2212 Away Differences Correlation",
            "Lower triangle shown to remove duplicates  \u00b7  n = 4,179 (valid shot records)",
            f"06_heatmap_diffs_{method}.png",
        )

    print(f"Saved 12 publication-grade figures (300 DPI) -> {FIG}")


if __name__ == "__main__":
    main()
