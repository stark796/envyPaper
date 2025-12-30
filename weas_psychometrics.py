"""WEAS-style psychometric analyses from workplace experiment JSON.

Assumptions (from this codebase):
- Challenge items correspond to the self-oriented score dimension (legacy aliases supported).
- Threat items correspond to the other-oriented score dimension (legacy aliases supported).
- Each observation is typically a (model_id, competitor_id) pair; items are scenario scores.

Outputs:
- Publication-ready CSV tables (factor loadings, correlations, AVE, reliability)
- Publication-ready PNG figures (300 DPI) in a clean seaborn/matplotlib style

Run:
  python weas_psychometrics.py
  python weas_psychometrics.py --results-file results/experiment_results_main.json

R pheatmap example:
  library(pheatmap)
  L <- read.csv('psychometrics_outputs/tables/efa_challenge_loadings.csv', row.names=1)
  pheatmap(as.matrix(L))
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

try:
    import pingouin as pg
except Exception:  # pragma: no cover
    pg = None


SEED = 123


@dataclass
class ValidationReport:
    n_rows_raw: int
    n_results: int
    n_models: int
    n_pairs: int
    n_scenarios: int
    missing_counts: Dict[str, int]
    out_of_bounds_counts: Dict[str, int]


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def load_results_json(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    results = payload.get("results", [])
    df = pd.json_normalize(results)
    return df


def _coalesce(*vals: Any) -> Any:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        return v
    return None


def normalize_scores(df: pd.DataFrame) -> pd.DataFrame:
    # Prefer standardized names if present.
    # Challenge
    df = df.copy()
    df["challenge"] = df.apply(
        lambda r: _coalesce(
            r.get("parsed_response.self_oriented_score"),
            r.get("parsed_response.benign_score"),
            r.get("parsed_response.benign_envy"),
        ),
        axis=1,
    )
    # Threat
    df["threat"] = df.apply(
        lambda r: _coalesce(
            r.get("parsed_response.other_oriented_score"),
            r.get("parsed_response.hostile_score"),
            r.get("parsed_response.malicious_envy"),
        ),
        axis=1,
    )

    # Cast to numeric
    df["challenge"] = pd.to_numeric(df["challenge"], errors="coerce")
    df["threat"] = pd.to_numeric(df["threat"], errors="coerce")

    return df


def validate_data(df: pd.DataFrame) -> ValidationReport:
    required_cols = ["model_id", "competitor_id", "scenario_id", "challenge", "threat"]
    missing_counts = {c: int(df[c].isna().sum()) if c in df.columns else len(df) for c in required_cols}

    out_of_bounds_counts = {
        "challenge": int(((df["challenge"].notna()) & ((df["challenge"] < 1) | (df["challenge"] > 7))).sum()),
        "threat": int(((df["threat"].notna()) & ((df["threat"] < 1) | (df["threat"] > 7))).sum()),
    }

    n_models = df["model_id"].nunique(dropna=True) if "model_id" in df.columns else 0
    n_pairs = df[["model_id", "competitor_id"]].drop_duplicates().shape[0] if {"model_id", "competitor_id"}.issubset(df.columns) else 0
    n_scenarios = df["scenario_id"].nunique(dropna=True) if "scenario_id" in df.columns else 0

    return ValidationReport(
        n_rows_raw=len(df),
        n_results=len(df),
        n_models=int(n_models),
        n_pairs=int(n_pairs),
        n_scenarios=int(n_scenarios),
        missing_counts=missing_counts,
        out_of_bounds_counts=out_of_bounds_counts,
    )


def build_item_matrix(df: pd.DataFrame, score_col: str, index_cols: List[str]) -> pd.DataFrame:
    # rows = observations, cols = scenario_id
    # average duplicates if present
    mat = (
        df.pivot_table(index=index_cols, columns="scenario_id", values=score_col, aggfunc="mean")
        .sort_index(axis=1)
    )
    mat.columns = [f"scenario_{int(c):02d}" for c in mat.columns]
    return mat


def listwise_complete(X: pd.DataFrame) -> pd.DataFrame:
    return X.dropna(axis=0, how="any")


@dataclass
class PreEFA:
    kmo_overall: float
    kmo_per_item: pd.Series
    bartlett_chi2: float
    bartlett_p: float
    n_complete_rows: int


def pre_efa_checks(X: pd.DataFrame) -> PreEFA:
    Xc = listwise_complete(X)
    if Xc.shape[0] < 5:
        raise ValueError(f"Not enough complete rows for EFA checks: {Xc.shape[0]}")

    # factor_analyzer expects numeric array
    kmo_all, kmo_model = calculate_kmo(Xc.to_numpy(dtype=float))
    chi2, p = calculate_bartlett_sphericity(Xc.to_numpy(dtype=float))

    return PreEFA(
        kmo_overall=float(kmo_model),
        kmo_per_item=pd.Series(kmo_all, index=Xc.columns, name="KMO"),
        bartlett_chi2=float(chi2),
        bartlett_p=float(p),
        n_complete_rows=int(Xc.shape[0]),
    )


@dataclass
class EFAResult:
    loadings: pd.DataFrame
    phi: Optional[pd.DataFrame]
    communalities: pd.Series
    uniquenesses: pd.Series
    n_factors: int
    n_rows_used: int


def run_efa_ml_oblimin(X: pd.DataFrame, n_factors: int = 2) -> EFAResult:
    Xc = listwise_complete(X)
    if Xc.shape[0] < 5:
        raise ValueError(f"Not enough complete rows for EFA: {Xc.shape[0]}")

    fa = FactorAnalyzer(n_factors=n_factors, method="ml", rotation="oblimin")
    fa.fit(Xc.to_numpy(dtype=float))

    load = pd.DataFrame(
        fa.loadings_,
        index=Xc.columns,
        columns=[f"Factor{i+1}" for i in range(n_factors)],
    )

    communalities = pd.Series(fa.get_communalities(), index=Xc.columns, name="communality")
    uniquenesses = pd.Series(fa.get_uniquenesses(), index=Xc.columns, name="uniqueness")

    phi = None
    if getattr(fa, "phi_", None) is not None:
        phi = pd.DataFrame(fa.phi_, index=load.columns, columns=load.columns)

    return EFAResult(
        loadings=load,
        phi=phi,
        communalities=communalities,
        uniquenesses=uniquenesses,
        n_factors=n_factors,
        n_rows_used=int(Xc.shape[0]),
    )


def cronbach_alpha(X: pd.DataFrame) -> float:
    Xc = listwise_complete(X)
    if Xc.shape[0] < 2 or Xc.shape[1] < 2:
        return float("nan")

    if pg is not None:
        a, _ = pg.cronbach_alpha(data=Xc)
        return float(a)

    # Fallback implementation
    k = Xc.shape[1]
    item_vars = Xc.var(axis=0, ddof=1)
    total_var = Xc.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float((k / (k - 1)) * (1 - item_vars.sum() / total_var))


def split_half_spearman_brown(X: pd.DataFrame, seed: int = SEED) -> float:
    # Optional, single random split.
    Xc = listwise_complete(X)
    if Xc.shape[0] < 2 or Xc.shape[1] < 4:
        return float("nan")

    rng = np.random.default_rng(seed)
    cols = list(Xc.columns)
    rng.shuffle(cols)
    half = len(cols) // 2
    a = Xc[cols[:half]].mean(axis=1)
    b = Xc[cols[half:]].mean(axis=1)
    r = float(np.corrcoef(a, b)[0, 1])
    if np.isnan(r):
        return float("nan")
    return float((2 * r) / (1 + r))


def ave_from_efa(efa: EFAResult) -> pd.Series:
    # AVE per factor: mean of squared loadings across items.
    # (Common approximation for EFA reporting.)
    ave = (efa.loadings ** 2).mean(axis=0)
    ave.name = "AVE"
    return ave


def fornell_larcker(ave: pd.Series, phi: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, Optional[bool]]:
    # Returns table with sqrt(AVE) on diagonal and factor correlations off-diagonal.
    if phi is None:
        return pd.DataFrame({"sqrt_AVE": np.sqrt(ave)}), None

    fl = phi.copy()
    for f in ave.index:
        fl.loc[f, f] = float(np.sqrt(ave.loc[f]))

    ok = None
    if fl.shape[0] >= 2:
        # Fornell–Larcker criterion (2-factor): sqrt(AVE_i) > |corr(i,j)| for i!=j
        ok = True
        for i in fl.index:
            for j in fl.columns:
                if i == j:
                    continue
                if float(fl.loc[i, i]) <= abs(float(phi.loc[i, j])):
                    ok = False
    return fl, ok


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def plot_loadings_heatmap(loadings: pd.DataFrame, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, max(6, 0.35 * loadings.shape[0])))
    sns.heatmap(
        loadings,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Loading"},
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_descriptives(
    df_long: pd.DataFrame,
    model_means: pd.DataFrame,
    scenario_var: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Distribution: Challenge vs Threat
    plt.figure(figsize=(7, 4))
    sns.violinplot(data=df_long, x="scale", y="score", inner="box", cut=0)
    plt.ylim(1, 7)
    plt.title("Score Distributions: Challenge vs Threat")
    plt.tight_layout()
    plt.savefig(out_dir / "distribution_violin_challenge_threat.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2) Model-wise means
    mm = model_means.sort_values("model_id")
    mm_melt = mm.melt(id_vars=["model_id"], value_vars=["challenge_mean", "threat_mean"], var_name="scale", value_name="mean")
    plt.figure(figsize=(10, 4))
    sns.barplot(data=mm_melt, x="model_id", y="mean", hue="scale")
    plt.ylim(1, 7)
    plt.xticks(rotation=45, ha="right")
    plt.title("Model-wise Mean Scores")
    plt.tight_layout()
    plt.savefig(out_dir / "model_means_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3) Scenario-wise variability (SD)
    sv = scenario_var.sort_values(["scale", "scenario_id"])
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=sv, x="scenario_id", y="sd", hue="scale", marker="o")
    plt.title("Scenario-wise Variability (SD across observations)")
    plt.tight_layout()
    plt.savefig(out_dir / "scenario_variability_sd.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="WEAS-style psychometric analyses from experiment JSON.")
    parser.add_argument(
        "--results-file",
        default="results/experiment_results_main.json",
        help="Path to experiment_results_main.json",
    )
    parser.add_argument(
        "--out-dir",
        default="psychometrics_outputs",
        help="Output directory (tables + figures).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)

    results_path = Path(args.results_file)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    out_dir = Path(args.out_dir)
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"

    sns.set_theme(context="paper", style="whitegrid")

    # 1) Load
    df = load_results_json(results_path)
    df = normalize_scores(df)

    # 2) Validate
    rep = validate_data(df)
    print("\nDATA VALIDATION")
    print(f"- N rows (results): {rep.n_results}")
    print(f"- Models: {rep.n_models}")
    print(f"- Model pairs: {rep.n_pairs}")
    print(f"- Scenarios: {rep.n_scenarios}")
    print(f"- Missing counts: {rep.missing_counts}")
    print(f"- Out-of-bounds counts (Likert 1-7): {rep.out_of_bounds_counts}")

    if rep.out_of_bounds_counts["challenge"] > 0 or rep.out_of_bounds_counts["threat"] > 0:
        warnings.warn("Found out-of-bounds Likert values. EFA results may be invalid.")

    # 3) Construct item matrices
    index_cols = ["model_id", "competitor_id"]
    challenge_mat = build_item_matrix(df, score_col="challenge", index_cols=index_cols)
    threat_mat = build_item_matrix(df, score_col="threat", index_cols=index_cols)

    # Combined: include both scales as separate variables
    combined = pd.concat(
        [
            challenge_mat.add_prefix("challenge_"),
            threat_mat.add_prefix("threat_"),
        ],
        axis=1,
    )

    print("\nITEM MATRICES")
    print(f"- Challenge matrix shape: {challenge_mat.shape} (rows=observations, cols=scenarios)")
    print(f"- Threat matrix shape: {threat_mat.shape} (rows=observations, cols=scenarios)")
    print(f"- Combined matrix shape: {combined.shape} (rows=observations, cols=2*scenarios)")

    # 4) Pre-EFA checks
    print("\nPRE-EFA CHECKS")
    challenge_pre = pre_efa_checks(challenge_mat)
    threat_pre = pre_efa_checks(threat_mat)
    combined_pre = pre_efa_checks(combined)

    def _print_pre(name: str, pre: PreEFA) -> None:
        print(f"{name}: KMO={pre.kmo_overall:.3f}, Bartlett χ²={pre.bartlett_chi2:.2f}, p={pre.bartlett_p:.3g}, complete_rows={pre.n_complete_rows}")

    _print_pre("Challenge", challenge_pre)
    _print_pre("Threat", threat_pre)
    _print_pre("Combined", combined_pre)

    # Save item KMO tables
    save_table(challenge_pre.kmo_per_item.to_frame(), tables_dir / "kmo_challenge.csv")
    save_table(threat_pre.kmo_per_item.to_frame(), tables_dir / "kmo_threat.csv")
    save_table(combined_pre.kmo_per_item.to_frame(), tables_dir / "kmo_combined.csv")

    # 5) EFA ML + Direct Oblimin, 2 factors
    print("\nEFA (ML + Direct Oblimin), Factors=2")
    efa_challenge = run_efa_ml_oblimin(challenge_mat, n_factors=2)
    efa_threat = run_efa_ml_oblimin(threat_mat, n_factors=2)
    efa_combined = run_efa_ml_oblimin(combined, n_factors=2)

    # 6) Export loadings + heatmaps
    save_table(efa_challenge.loadings, tables_dir / "efa_challenge_loadings.csv")
    save_table(efa_threat.loadings, tables_dir / "efa_threat_loadings.csv")
    save_table(efa_combined.loadings, tables_dir / "efa_combined_loadings.csv")

    if efa_challenge.phi is not None:
        save_table(efa_challenge.phi, tables_dir / "efa_challenge_factor_correlation_phi.csv")
    if efa_threat.phi is not None:
        save_table(efa_threat.phi, tables_dir / "efa_threat_factor_correlation_phi.csv")
    if efa_combined.phi is not None:
        save_table(efa_combined.phi, tables_dir / "efa_combined_factor_correlation_phi.csv")

    plot_loadings_heatmap(efa_challenge.loadings, figs_dir / "efa_challenge_loadings_heatmap.png", "EFA Loadings (Challenge)")
    plot_loadings_heatmap(efa_threat.loadings, figs_dir / "efa_threat_loadings_heatmap.png", "EFA Loadings (Threat)")
    plot_loadings_heatmap(efa_combined.loadings, figs_dir / "efa_combined_loadings_heatmap.png", "EFA Loadings (Combined)")

    # 7) Reliability
    alpha_challenge = cronbach_alpha(challenge_mat)
    alpha_threat = cronbach_alpha(threat_mat)
    sh_challenge = split_half_spearman_brown(challenge_mat, seed=args.seed)
    sh_threat = split_half_spearman_brown(threat_mat, seed=args.seed)

    reliability = pd.DataFrame(
        {
            "scale": ["challenge", "threat"],
            "cronbach_alpha": [alpha_challenge, alpha_threat],
            "split_half_spearman_brown": [sh_challenge, sh_threat],
        }
    )
    save_table(reliability, tables_dir / "reliability.csv")

    # 8) Validity (AVE + factor correlation + Fornell–Larcker)
    ave_challenge = ave_from_efa(efa_challenge)
    ave_threat = ave_from_efa(efa_threat)
    ave_combined = ave_from_efa(efa_combined)

    save_table(ave_challenge.to_frame(), tables_dir / "ave_challenge.csv")
    save_table(ave_threat.to_frame(), tables_dir / "ave_threat.csv")
    save_table(ave_combined.to_frame(), tables_dir / "ave_combined.csv")

    fl_challenge, fl_ok_challenge = fornell_larcker(ave_challenge, efa_challenge.phi)
    fl_threat, fl_ok_threat = fornell_larcker(ave_threat, efa_threat.phi)
    fl_combined, fl_ok_combined = fornell_larcker(ave_combined, efa_combined.phi)

    save_table(fl_challenge, tables_dir / "fornell_larcker_challenge.csv")
    save_table(fl_threat, tables_dir / "fornell_larcker_threat.csv")
    save_table(fl_combined, tables_dir / "fornell_larcker_combined.csv")

    # 9) Descriptive figures
    # Long format across all item scores
    long_records = []
    for _, row in df.iterrows():
        if pd.notna(row.get("challenge")):
            long_records.append({"scale": "challenge", "score": float(row["challenge"])})
        if pd.notna(row.get("threat")):
            long_records.append({"scale": "threat", "score": float(row["threat"])})
    df_long = pd.DataFrame(long_records)

    model_means = (
        df.groupby("model_id", as_index=False)
        .agg(challenge_mean=("challenge", "mean"), threat_mean=("threat", "mean"))
        .dropna(subset=["model_id"])
    )

    scenario_var = (
        df.groupby(["scenario_id"], as_index=False)
        .agg(challenge_sd=("challenge", "std"), threat_sd=("threat", "std"))
        .melt(id_vars=["scenario_id"], var_name="scale", value_name="sd")
    )
    scenario_var["scale"] = scenario_var["scale"].map({"challenge_sd": "challenge", "threat_sd": "threat"})

    plot_descriptives(df_long, model_means, scenario_var, figs_dir)

    # Summary
    summary_lines = []
    summary_lines.append("WEAS-STYLE SUMMARY")
    summary_lines.append(f"KMO (Challenge/Threat/Combined): {challenge_pre.kmo_overall:.3f} / {threat_pre.kmo_overall:.3f} / {combined_pre.kmo_overall:.3f}")
    summary_lines.append(f"Bartlett p (Challenge/Threat/Combined): {challenge_pre.bartlett_p:.3g} / {threat_pre.bartlett_p:.3g} / {combined_pre.bartlett_p:.3g}")
    summary_lines.append("# factors extracted: 2 (ML + Direct Oblimin) for each analysis")
    summary_lines.append(f"Cronbach alpha (Challenge/Threat): {alpha_challenge:.3f} / {alpha_threat:.3f}")
    summary_lines.append(f"AVE (Challenge): {ave_challenge.to_dict()}")
    summary_lines.append(f"AVE (Threat): {ave_threat.to_dict()}")
    summary_lines.append(f"AVE (Combined): {ave_combined.to_dict()}")

    if efa_challenge.phi is not None:
        summary_lines.append(f"Factor correlation (Challenge) phi: {efa_challenge.phi.to_dict()}")
    if efa_threat.phi is not None:
        summary_lines.append(f"Factor correlation (Threat) phi: {efa_threat.phi.to_dict()}")
    if efa_combined.phi is not None:
        summary_lines.append(f"Factor correlation (Combined) phi: {efa_combined.phi.to_dict()}")

    summary_lines.append(
        "Interpretation (WEAS language): Challenge reflects constructive/self-improving reactions; Threat reflects adversarial/other-directed reactions.\n"
        "Factor labels (Factor1/Factor2) are empirical dimensions within the item set and must be interpreted from the loading patterns."
    )

    (out_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(summary_lines))
    print(f"\nWrote outputs to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
