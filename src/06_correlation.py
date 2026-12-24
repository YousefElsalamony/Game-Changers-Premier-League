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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, FIG, PERIODS, TAB, load, shots_ok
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

RNG = np.random.default_rng(42)

HEATMAP_Y_LABELS = {
    "FTHG": "Home Goals (FTHG)",
    "FTAG": "Away Goals (FTAG)",
    "GoalDiff": "Goal Diff",
    "HS": "Home Shots (HS)",
    "AS": "Away Shots (AS)",
    "HST": "Home SoT (HST)",
    "AST": "Away SoT (AST)",
    "HF": "Home Fouls (HF)",
    "AF": "Away Fouls (AF)",
    "HC": "Home Corners (HC)",
    "AC": "Away Corners (AC)",
    "HY": "Home Yellow (HY)",
    "AY": "Away Yellow (AY)",
    "HR": "Home Red (HR)",
    "AR": "Away Red (AR)",
    "ShotsDiff": "Shots Diff",
    "ShotsOnTargetDiff": "SoT Diff",
    "CornersDiff": "Corners Diff",
    "FoulsDiff": "Fouls Diff",
    "YellowDiff": "Yellow Diff",
    "RedDiff": "Red Diff",
}

HEATMAP_CORE_X_LABELS = {
    "FTHG": "FTHG",
    "FTAG": "FTAG",
    "GoalDiff": "GoalDiff",
    "HS": "HS",
    "AS": "AS",
    "HST": "HST",
    "AST": "AST",
    "HF": "HF",
    "AF": "AF",
    "HC": "HC",
    "AC": "AC",
    "HY": "HY",
    "AY": "AY",
    "HR": "HR",
    "AR": "AR",
}

HEATMAP_DIFF_X_LABELS = {
    "GoalDiff": "Goal\nDiff",
    "ShotsDiff": "Shots\nDiff",
    "ShotsOnTargetDiff": "SoT\nDiff",
    "CornersDiff": "Corners\nDiff",
    "FoulsDiff": "Fouls\nDiff",
    "YellowDiff": "Yellow\nDiff",
    "RedDiff": "Red\nDiff",
}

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
    if p_val == 0.0:
        return "p < 1e\u2212300"
    return f"p = {p_val:.2e}".replace("-", "\u2212")


def _ticks_in_bounds(lo: float, hi: float, step: int, non_negative: bool) -> np.ndarray:
    start = 0 if non_negative else int(np.ceil(lo / step) * step)
    stop = int(np.floor(hi / step) * step)
    return np.arange(start, stop + 1, step)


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
    x_step: int = 2,
    y_step: int = 2,
    signed_x: bool = False,
    signed_y: bool = False,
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

    fig, ax = plt.subplots(figsize=(8.9, 5.6))
    if zero_lines:
        ax.axhline(0, color=PALETTE["slate"], linestyle=":", linewidth=0.95, alpha=0.70, zorder=1)
        ax.axvline(0, color=PALETTE["slate"], linestyle=":", linewidth=0.95, alpha=0.70, zorder=1)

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
        label=f"Linear fit (slope = {fmt_signed(float(slope), 2)}, 95% CI)", zorder=4,
    )

    # Guarantee zero clipped points even after jitter while preserving matched scales.
    x_lo = float(x_plot.min()) - 0.65
    x_hi = float(x_plot.max()) + 0.65
    y_lo = float(y_plot.min()) - 0.65
    y_hi = float(y_plot.max()) + 0.65
    if xlim is not None:
        x_lo = min(xlim[0], x_lo)
        x_hi = max(xlim[1], x_hi)
    if ylim is not None:
        y_lo = min(ylim[0], y_lo)
        y_hi = max(ylim[1], y_hi)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(_ticks_in_bounds(x_lo, x_hi, x_step, non_negative=not signed_x))
    ax.set_yticks(_ticks_in_bounds(y_lo, y_hi, y_step, non_negative=not signed_y))
    if signed_x:
        ax.xaxis.set_major_formatter(signed_tick_formatter(0))
    if signed_y:
        ax.yaxis.set_major_formatter(signed_tick_formatter(0))
    if zero_lines and signed_y:
        add_direction_badges(
            ax,
            pos_label="\u2191 Home win (+)",
            neg_label="\u2193 Away win (\u2212)",
            pos_xy=(0.015, 0.96),
            neg_xy=(0.985, 0.04),
            pos_ha="left",
            neg_ha="right",
        )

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
        "Correlation  |  Association does not imply causation",
        extra_top=0.10,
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

    y_labels = [HEATMAP_Y_LABELS.get(c, c) for c in resolved]
    num_df = df[resolved].apply(pd.to_numeric, errors="coerce")
    corr_matrix = num_df.corr(method=method)
    values = corr_matrix.values
    n = len(resolved)

    mask_upper_and_diag = np.triu(np.ones((n, n), dtype=bool), k=0)
    masked_vals = np.ma.array(values, mask=mask_upper_and_diag)

    is_small = n <= 8
    if is_small:
        x_labels = [HEATMAP_DIFF_X_LABELS.get(c, HEATMAP_Y_LABELS.get(c, c)) for c in resolved]
        figsize = (9.0, 7.3)
        cell_fs = 10.2
        tick_fs = 9.6
        x_rot, x_ha, x_va = 0, "center", "top"
    else:
        x_labels = [HEATMAP_CORE_X_LABELS.get(c, c) for c in resolved]
        figsize = (11.8, 10.0)
        cell_fs = 8.2
        tick_fs = 9.4
        x_rot, x_ha, x_va = 38, "right", "top"

    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(masked_vals, vmin=-1, vmax=1, cmap=cmap, interpolation="nearest")

    # Neutral diagonal cells so red/blue intensity highlights real cross-variable correlations.
    for i in range(n):
        ax.add_patch(
            Rectangle(
                (i - 0.5, i - 0.5), 1.0, 1.0,
                facecolor=PALETTE["diag_bg"], edgecolor="white", linewidth=1.3, zorder=2,
            )
        )
        ax.text(
            i, i, "1.00",
            ha="center", va="center", color=PALETTE["muted"],
            fontsize=cell_fs, fontweight="normal", zorder=3,
        )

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
    ax.set_xticklabels(x_labels, rotation=x_rot, ha=x_ha, va=x_va, rotation_mode="anchor", fontsize=tick_fs, color=PALETTE["text"])
    ax.set_yticklabels(y_labels, va="center", fontsize=tick_fs, color=PALETTE["text"])

    for i in range(n):
        for j in range(i):
            val = float(values[i, j])
            if abs(val) < 0.005:
                val = 0.0
            val_str = f"{val:.2f}".replace("-", "\u2212")
            text_color = "white" if abs(val) >= 0.58 else PALETTE["text"]
            ax.text(
                j, i, val_str,
                ha="center", va="center", color=text_color,
                fontsize=cell_fs, fontweight="bold" if abs(val) >= 0.30 else "normal",
                zorder=3,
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
        "Correlation matrix  |  Association does not imply causation",
        extra_top=0.04,
    )
    save_chart(fig, FIG / filename)


def main() -> None:
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    df_all = ensure_totals_and_diffs(load())
    df_shots = ensure_totals_and_diffs(shots_ok(load()))
    n_shots = len(df_shots)
    print(f"Loaded all matches -> shape: {df_all.shape} | valid shots_ok -> shape: {df_shots.shape}")

    # Dynamic matched bounds for paired Home/Away plots (guarantees identical scales & zero clipping).
    sot_max = float(max(df_shots["HST"].max(), df_shots["AST"].max()))
    goal_max = float(max(df_all["FTHG"].max(), df_all["FTAG"].max()))
    foul_max = float(max(df_all["HF"].max(), df_all["AF"].max()))
    yc_max = float(max(df_all["HY"].max(), df_all["AY"].max()))
    gd_abs = float(max(abs(df_all["GoalDiff"].min()), abs(df_all["GoalDiff"].max())))

    sot_xlim = (-0.8, sot_max + 0.9)
    goal_lim = (-0.8, goal_max + 0.9)
    foul_xlim = (-1.0, foul_max + 1.1)
    yc_ylim = (-0.8, yc_max + 0.9)
    gd_ylim = (-gd_abs - 1.0, gd_abs + 1.0)

    summary_rows: list[dict] = []

    scatter_specs = [
        (df_shots, "HST", "FTHG", "Home Shots on Target vs Home Goals", "Home Shots on Target (HST)", "Full-Time Home Goals (FTHG)", "06_scatter_hst_vs_fthg.png", PALETTE["teal"], 0.12, 0.12, 0.24, False, sot_xlim, goal_lim, 2, 1, False, False),
        (df_shots, "AST", "FTAG", "Away Shots on Target vs Away Goals", "Away Shots on Target (AST)", "Full-Time Away Goals (FTAG)", "06_scatter_ast_vs_ftag.png", PALETTE["teal"], 0.12, 0.12, 0.24, False, sot_xlim, goal_lim, 2, 1, False, False),
        (df_shots, "ShotsOnTargetDiff", "GoalDiff", "Shots on Target Diff vs Goal Difference", "Shots on Target Diff (HST \u2212 AST; + Home more)", "Goal Difference (Home \u2212 Away)", "06_scatter_shotsontargetdiff_vs_goaldiff.png", PALETTE["navy"], 0.12, 0.12, 0.24, True, None, gd_ylim, 5, 2, True, True),
        (df_all, "CornersDiff", "GoalDiff", "Corners Difference vs Goal Difference", "Corners Difference (HC \u2212 AC; + Home more)", "Goal Difference (Home \u2212 Away)", "06_scatter_cornersdiff_vs_goaldiff.png", PALETTE["navy"], 0.12, 0.12, 0.24, True, None, gd_ylim, 5, 2, True, True),
        (df_all, "TotalFouls", "TotalYellow", "Total Fouls vs Total Yellow Cards", "Total Fouls (HF + AF)", "Total Yellow Cards (HY + AY)", "06_scatter_totalfouls_vs_totalyellow.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, None, None, 5, 2, False, False),
        (df_all, "HF", "HY", "Home Fouls vs Home Yellow Cards", "Home Fouls Committed (HF)", "Home Yellow Cards (HY)", "06_scatter_hf_vs_hy.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, foul_xlim, yc_ylim, 5, 1, False, False),
        (df_all, "AF", "AY", "Away Fouls vs Away Yellow Cards", "Away Fouls Committed (AF)", "Away Yellow Cards (AY)", "06_scatter_af_vs_ay.png", PALETTE["purple"], 0.12, 0.12, 0.24, False, foul_xlim, yc_ylim, 5, 1, False, False),
        (df_all, "FTHG", "FTAG", "Home Goals vs Away Goals", "Full-Time Home Goals (FTHG)", "Full-Time Away Goals (FTAG)", "06_scatter_fthg_vs_ftag.png", PALETTE["amber"], 0.14, 0.14, 0.20, False, goal_lim, goal_lim, 1, 1, False, False),
    ]

    for data, x_key, y_key, title, xlabel, ylabel, fname, color, jx, jy, alpha, zlines, xlim, ylim, xs, ys, sx, sy in scatter_specs:
        row = save_scatter(
            data, x_key, y_key, title, xlabel, ylabel, fname,
            color=color, jitter_x=jx, jitter_y=jy, alpha=alpha, zero_lines=zlines,
            xlim=xlim, ylim=ylim, x_step=xs, y_step=ys, signed_x=sx, signed_y=sy,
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
            f"Lower triangle shown  \u00b7  n = {n_shots:,} (valid shot records)",
            f"06_heatmap_core_{method}.png",
        )
        save_heatmap(
            df_shots, diff_cols, method, label,
            "Home \u2212 Away Differences Correlation",
            f"All variables defined as Home \u2212 Away  \u00b7  n = {n_shots:,} (valid shot records)",
            f"06_heatmap_diffs_{method}.png",
        )

    print(f"Saved 12 publication-grade figures (300 DPI) -> {FIG}")


if __name__ == "__main__":
    main()
