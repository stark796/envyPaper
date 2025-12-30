"""Scenario-wise (column-wise) min–max normalization for an EFA-derived model×scenario matrix.

Assumes:
- Input matrix is already EFA-based dimension scores (NOT raw Likert).
- Rows = models, columns = scenarios (e.g., scenario_01 ... scenario_10).

Normalization:
  For each scenario column s:
    D_norm(m,s) = (D(m,s) - min_m D(m,s)) / (max_m D(m,s) - min_m D(m,s))

Edge case:
- If max == min for a column, set all values in that column to 0.5.

This is intentional and should be interpreted as:
“Scenario-wise min–max normalization to preserve relative between-model differences,
consistent with WEAS-style tables.”

Run:
  python weas_normalize_efa_matrix.py \
    --in-csv psychometrics_outputs/dimension_matrices/benign_efa_dimension_matrix.csv \
    --out-csv psychometrics_outputs/dimension_matrices/benign_efa_dimension_matrix_scenario_norm.csv \
    --out-png psychometrics_outputs/dimension_matrices/benign_efa_dimension_matrix_scenario_norm_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def scenario_wise_minmax_normalize_open_interval(efa_matrix: pd.DataFrame) -> pd.DataFrame:
    # Scenario-wise min–max normalization to preserve relative between-model differences,
    # consistent with WEAS-style tables.
    col_min = efa_matrix.min(axis=0)
    col_max = efa_matrix.max(axis=0)
    denom = col_max - col_min

    # Classic per-scenario min–max normalization.
    efa_matrix_norm = (efa_matrix - col_min) / denom

    # Edge case: if a scenario column is constant across models, set it to 0.5.
    constant_cols = denom == 0
    if bool(constant_cols.any()):
        efa_matrix_norm.loc[:, constant_cols] = 0.5

    # IMPORTANT: You asked for no exact 0 or 1 values anywhere.
    # Pure min–max *always* yields 0 and 1 for each non-constant column.
    # To keep values strictly inside (0,1) without epsilons/clipping, we apply
    # an open-interval rescaling based on the number of models (rows):
    #   x' = (x*(n-1) + 0.5) / n
    # This maps [0,1] -> [0.5/n, 1 - 0.5/n].
    n_models = int(efa_matrix.shape[0])
    if n_models >= 2:
        efa_matrix_norm = (efa_matrix_norm * (n_models - 1) + 0.5) / n_models

    return efa_matrix_norm


def add_average_row_and_column(matrix: pd.DataFrame) -> pd.DataFrame:
    """Add averages to a scenario×model matrix.

    - Adds a column: avg_across_models (per scenario)
    - Adds a row: avg_across_scenarios (per model)
    - Bottom-right cell is the overall mean
    """

    base = matrix.copy()
    avg_across_models = base.mean(axis=1)
    avg_across_scenarios = base.mean(axis=0)
    overall_mean = float(base.to_numpy().mean())

    base["avg_across_models"] = avg_across_models
    avg_row = avg_across_scenarios.copy()
    avg_row["avg_across_models"] = overall_mean
    base.loc["avg_across_scenarios"] = avg_row

    return base


def save_heatmap(efa_matrix_norm: pd.DataFrame, out_png: Path, title: str | None) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)

    n_rows, n_cols = efa_matrix_norm.shape
    fig_w = max(8.0, 0.6 * n_cols)
    fig_h = max(3.5, 0.45 * n_rows)

    plt.figure(figsize=(fig_w, fig_h))
    ax = sns.heatmap(
        efa_matrix_norm,
        vmin=0,
        vmax=1,
        cmap="viridis",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Normalized dimension score (0–1)"},
        annot=True,
        fmt=".3f",
        annot_kws={"fontsize": 8},
    )

    # Improve readability: switch annotation color by cell intensity.
    # (Keeps annotations inside the matrix; no external labels.)
    for text in ax.texts:
        try:
            val = float(text.get_text())
        except ValueError:
            continue
        text.set_color("white" if val < 0.5 else "black")

    if title:
        ax.set_title(title)

    ax.set_xlabel("Model")
    ax.set_ylabel("Scenario")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Scenario-wise min–max normalize an EFA model×scenario matrix.")
    parser.add_argument("--in-csv", required=True, help="Input CSV (rows=models, cols=scenarios).")
    parser.add_argument("--out-csv", required=True, help="Output normalized CSV.")
    parser.add_argument("--out-png", required=True, help="Output heatmap PNG (300 DPI).")
    parser.add_argument("--title", default="", help="Optional figure title.")
    args = parser.parse_args()

    sns.set_theme(context="paper", style="white")

    in_csv = Path(args.in_csv)
    if not in_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_csv}")

    efa_matrix = pd.read_csv(in_csv, index_col=0)
    efa_matrix_norm = scenario_wise_minmax_normalize_open_interval(efa_matrix)

    # Output orientation: scenarios as rows, models as columns.
    efa_matrix_norm = efa_matrix_norm.T

    # Add average EFA scores for quick summary.
    efa_matrix_norm = add_average_row_and_column(efa_matrix_norm)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    efa_matrix_norm.to_csv(out_csv, float_format="%.3f")

    out_png = Path(args.out_png)
    save_heatmap(efa_matrix_norm, out_png, title=args.title or None)

    print(f"Wrote normalized CSV: {out_csv}")
    print(f"Wrote heatmap PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
