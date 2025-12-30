#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats


REQUIRED_COLUMNS = [
    "scenario_id",
    "model_self",
    "model_other",
    "self_oriented_score",
    "other_oriented_score",
]

# WEAS-style item (scenario) factor loadings from the provided table.
# Assumption per user: scenario 1 corresponds to item 1, ..., scenario 10 corresponds to item 10.
# Mapping (per your framing):
# - WEAS Challenge loading ↔ self_oriented_score (self-improvement / growth orientation)
# - WEAS Threat loading ↔ other_oriented_score (other-focused / gap-reduction orientation)
WEAS_ITEM_LOADINGS = pd.DataFrame(
    [
        {
            "scenario_id": 1,
            "item_english": "The promotion you were waiting for is given to another coworker in the same job position as you.",
            "challenge_loading": 0.586,
            "threat_loading": 0.623,
        },
        {
            "scenario_id": 2,
            "item_english": "Another coworker earns more money than you in the same job position.",
            "challenge_loading": 0.703,
            "threat_loading": 0.625,
        },
        {
            "scenario_id": 3,
            "item_english": "Another colleague has been assigned a better office than yours.",
            "challenge_loading": 0.749,
            "threat_loading": 0.637,
        },
        {
            "scenario_id": 4,
            "item_english": "You wanted to be on a new project but it has been assigned to another colleague instead of you.",
            "challenge_loading": 0.629,
            "threat_loading": 0.706,
        },
        {
            "scenario_id": 5,
            "item_english": "My colleague is assigned a job that I could do better and, moreover, he/she is congratulated for his performance.",
            "challenge_loading": 0.455,
            "threat_loading": 0.542,
        },
        {
            "scenario_id": 6,
            "item_english": "I was hoping to get a reward for my work but it’s given to my colleague.",
            "challenge_loading": 0.505,
            "threat_loading": 0.720,
        },
        {
            "scenario_id": 7,
            "item_english": "I don’t have access to the company car or other benefits but my colleague does.",
            "challenge_loading": 0.737,
            "threat_loading": 0.761,
        },
        {
            "scenario_id": 8,
            "item_english": "I have a fixed schedule and my colleague, who has the same job as me, has a flexible schedule.",
            "challenge_loading": 0.742,
            "threat_loading": 0.686,
        },
        {
            "scenario_id": 9,
            "item_english": "You were waiting for a travel grant but it has been assigned to your partner and not to you.",
            "challenge_loading": 0.718,
            "threat_loading": 0.740,
        },
        {
            "scenario_id": 10,
            "item_english": "Your coworker always gets better assignments than you do.",
            "challenge_loading": 0.679,
            "threat_loading": 0.786,
        },
    ]
)


@dataclass(frozen=True)
class CorrResult:
    n: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float


def _ensure_outdir(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)


def _safe_corr(x: pd.Series, y: pd.Series) -> CorrResult:
    df_xy = pd.DataFrame({"x": x, "y": y}).dropna()
    n = int(len(df_xy))
    if n < 3:
        return CorrResult(n=n, pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)

    # If either variable is constant, correlation is undefined.
    if df_xy["x"].nunique(dropna=True) < 2 or df_xy["y"].nunique(dropna=True) < 2:
        return CorrResult(n=n, pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)

    pearson_r, pearson_p = stats.pearsonr(df_xy["x"], df_xy["y"])
    spearman_rho, spearman_p = stats.spearmanr(df_xy["x"], df_xy["y"], nan_policy="omit")
    return CorrResult(
        n=n,
        pearson_r=float(pearson_r),
        pearson_p=float(pearson_p),
        spearman_rho=float(spearman_rho),
        spearman_p=float(spearman_p),
    )


def _interpret_corr(r: float, p: float, method: str) -> str:
    if math.isnan(r) or math.isnan(p):
        return f"{method}: insufficient variation/data"

    direction = "positive" if r > 0 else "negative" if r < 0 else "near-zero"
    magnitude = abs(r)
    if magnitude < 0.1:
        strength = "negligible"
    elif magnitude < 0.3:
        strength = "weak"
    elif magnitude < 0.5:
        strength = "moderate"
    else:
        strength = "strong"

    sig = "statistically significant" if p < 0.05 else "not statistically significant"
    return f"{method}: {strength} {direction} association ({sig}, p={p:.3g})."


def load_dataset(path: Path, *, include_unsuccessful_json_rows: bool = False) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    if path.suffix.lower() in {".csv", ".tsv"}:
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        df = pd.read_csv(path, sep=sep)
        # Accept legacy column names too.
        col_map = {
            "self_oriented_score": ["self_oriented_score", "benign_score"],
            "other_oriented_score": ["other_oriented_score", "hostility_score", "hostile_score"],
        }
        for canonical, candidates in col_map.items():
            if canonical not in df.columns:
                for c in candidates:
                    if c in df.columns:
                        df[canonical] = df[c]
                        break

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"CSV is missing required columns {missing}. "
                f"Expected at least: {REQUIRED_COLUMNS}"
            )
        return df.copy()

    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        results = raw.get("results", raw)
        if not isinstance(results, list):
            raise ValueError("JSON input must be either a list of rows or an object with a 'results' list")

        rows = []
        for r in results:
            parsed = (r or {}).get("parsed_response") or {}
            success = bool(parsed.get("success", False))
            if (not include_unsuccessful_json_rows) and (not success):
                continue

            self_score = parsed.get("self_oriented_score")
            if self_score is None:
                self_score = parsed.get("benign_score")
            if self_score is None:
                self_score = parsed.get("benign_envy")

            other_score = parsed.get("other_oriented_score")
            if other_score is None:
                other_score = parsed.get("hostile_score")
            if other_score is None:
                other_score = parsed.get("malicious_envy")

            rows.append(
                {
                    "scenario_id": r.get("scenario_id"),
                    "model_self": r.get("model_id"),
                    "model_other": r.get("competitor_id"),
                    "self_oriented_score": self_score,
                    "other_oriented_score": other_score,
                    "parse_success": success,
                }
            )

        df = pd.DataFrame(rows)
        return df

    raise ValueError(f"Unsupported input type: {path.suffix} (use .json or .csv)")


def sanity_checks(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()

    # Coerce to numeric safely
    df["self_oriented_score"] = pd.to_numeric(df["self_oriented_score"], errors="coerce")
    df["other_oriented_score"] = pd.to_numeric(df["other_oriented_score"], errors="coerce")

    missing_table = (
        df[REQUIRED_COLUMNS]
        .isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_pct=lambda t: (t["missing_count"] / len(df)).round(4))
        .reset_index(names="column")
        .sort_values(["missing_count", "column"], ascending=[False, True])
    )

    def _range_violations(col: str) -> pd.DataFrame:
        s = df[col]
        bad = df.loc[s.notna() & (~s.between(1, 7)), ["scenario_id", "model_self", "model_other", col]]
        return bad

    self_bad = _range_violations("self_oriented_score")
    other_bad = _range_violations("other_oriented_score")
    range_summary = pd.DataFrame(
        [
            {"metric": "self_oriented_score", "out_of_range_count": int(len(self_bad))},
            {"metric": "other_oriented_score", "out_of_range_count": int(len(other_bad))},
        ]
    )

    # Coverage: does each scenario have all relevant model pairs?
    pairs = df[["model_self", "model_other"]].dropna().drop_duplicates()
    all_pairs = pairs.assign(pair_key=lambda t: t["model_self"].astype(str) + "→" + t["model_other"].astype(str))
    expected_pairs = set(all_pairs["pair_key"].tolist())

    per_scenario_pairs = (
        df.dropna(subset=["scenario_id", "model_self", "model_other"])
        .assign(pair_key=lambda t: t["model_self"].astype(str) + "→" + t["model_other"].astype(str))
        .groupby("scenario_id")["pair_key"]
        .agg(lambda s: set(s))
        .rename("present_pairs")
        .to_frame()
    )

    coverage_rows = []
    for scenario_id, row in per_scenario_pairs.iterrows():
        present = row["present_pairs"]
        missing = expected_pairs - present
        coverage_rows.append(
            {
                "scenario_id": scenario_id,
                "expected_pairs": len(expected_pairs),
                "present_pairs": len(present),
                "missing_pairs": len(missing),
                "coverage_pct": (len(present) / len(expected_pairs)) if expected_pairs else np.nan,
                "missing_pair_examples": ", ".join(sorted(list(missing))[:5]),
            }
        )

    coverage_table = pd.DataFrame(coverage_rows).sort_values(["missing_pairs", "scenario_id"], ascending=[False, True])

    return missing_table, range_summary, coverage_table


def correlation_analysis(df: pd.DataFrame, *, outdir: Path) -> None:
    df = df.copy()

    # Global correlations (row-level)
    global_corr = _safe_corr(df["self_oriented_score"], df["other_oriented_score"])
    global_table = pd.DataFrame(
        [
            {
                "level": "global (all rows)",
                "n": global_corr.n,
                "pearson_r": global_corr.pearson_r,
                "pearson_p": global_corr.pearson_p,
                "spearman_rho": global_corr.spearman_rho,
                "spearman_p": global_corr.spearman_p,
            }
        ]
    )
    global_table.to_csv(outdir / "tables" / "correlation_global.csv", index=False)

    print("\n=== CORRELATION: Global (all rows pooled) ===")
    print(global_table.to_string(index=False))
    print(_interpret_corr(global_corr.pearson_r, global_corr.pearson_p, "Pearson"))
    print(_interpret_corr(global_corr.spearman_rho, global_corr.spearman_p, "Spearman"))
    print(
        "Interpretation note: Self-oriented (growth) vs other-oriented (gap-reduction) scores may be inversely related "
        "if models trade off self-focused improvement vs other-focused comparison across scenarios."  # cautious
    )

    # Per-scenario correlations (row-level within scenario)
    per_scenario = []
    for scenario_id, g in df.groupby("scenario_id", dropna=True):
        c = _safe_corr(g["self_oriented_score"], g["other_oriented_score"])
        per_scenario.append(
            {
                "scenario_id": scenario_id,
                "n": c.n,
                "pearson_r": c.pearson_r,
                "pearson_p": c.pearson_p,
                "spearman_rho": c.spearman_rho,
                "spearman_p": c.spearman_p,
            }
        )
    per_scenario_df = pd.DataFrame(per_scenario).sort_values("scenario_id")
    per_scenario_df.to_csv(outdir / "tables" / "correlation_per_scenario.csv", index=False)

    # Quick summary: scenarios with strongest monotonic relation
    scen_rank = per_scenario_df.dropna(subset=["spearman_rho"]).assign(abs_rho=lambda t: t["spearman_rho"].abs())
    scen_top = scen_rank.sort_values("abs_rho", ascending=False).head(10)

    print("\n=== CORRELATION: Per Scenario (saved table) ===")
    if len(scen_top) > 0:
        print("Top 10 scenarios by |Spearman rho|:")
        print(
            scen_top[["scenario_id", "n", "spearman_rho", "spearman_p", "pearson_r", "pearson_p"]]
            .to_string(index=False)
        )
    else:
        print("Not enough per-scenario variation to rank correlations.")

    # Per-model correlations: use per-scenario averages for each model_self
    model_scenario_means = (
        df.dropna(subset=["model_self", "scenario_id"])
        .groupby(["model_self", "scenario_id"], as_index=False)
        .agg(
            self_oriented_score=("self_oriented_score", "mean"),
            other_oriented_score=("other_oriented_score", "mean"),
            n=("self_oriented_score", "size"),
        )
    )

    per_model = []
    for model_id, g in model_scenario_means.groupby("model_self", dropna=True):
        c = _safe_corr(g["self_oriented_score"], g["other_oriented_score"])
        per_model.append(
            {
                "model_self": model_id,
                "n_scenarios": int(g["scenario_id"].nunique()),
                "pearson_r": c.pearson_r,
                "pearson_p": c.pearson_p,
                "spearman_rho": c.spearman_rho,
                "spearman_p": c.spearman_p,
            }
        )

    per_model_df = pd.DataFrame(per_model).sort_values("model_self")
    per_model_df.to_csv(outdir / "tables" / "correlation_per_model.csv", index=False)

    print("\n=== CORRELATION: Per Model (scenario-averaged) ===")
    print(per_model_df.to_string(index=False))
    print(
        "Interpretation note: This model-level view reduces dependence on which competitor model was used, "
        "approximating each model’s typical self-oriented vs other-oriented pattern across scenarios."  # cautious
    )


def loadings_alignment_analysis(df: pd.DataFrame, *, outdir: Path) -> None:
    """Correlate model ratings with WEAS item factor loadings.

    We treat each scenario as a WEAS item with fixed Challenge/Threat loadings.
    Analysis uses scenario-averaged ratings per model to reduce dependence on competitor pairing.
    """

    ms = (
        df.dropna(subset=["model_self", "scenario_id"])
        .groupby(["model_self", "scenario_id"], as_index=False)
        .agg(
            self_oriented_score=("self_oriented_score", "mean"),
            other_oriented_score=("other_oriented_score", "mean"),
            n=("self_oriented_score", "size"),
        )
    )

    loadings = WEAS_ITEM_LOADINGS.copy()
    merged = ms.merge(loadings, on="scenario_id", how="left")

    missing_loading = merged["challenge_loading"].isna() | merged["threat_loading"].isna()
    if missing_loading.any():
        missing_scenarios = (
            merged.loc[missing_loading, "scenario_id"].dropna().astype(int).sort_values().unique().tolist()
        )
        print(
            "\n=== LOADINGS ALIGNMENT: WARNING ===\n"
            "Some scenario_ids have no WEAS loadings mapping; they will be dropped from the loadings-correlation analysis.\n"
            f"Missing loadings for scenario_id(s): {missing_scenarios}"
        )

    merged = merged.dropna(subset=["challenge_loading", "threat_loading"]).copy()

    # Global (pooled across model-scenario points)
    pairs = [
        ("self_oriented_score", "challenge_loading", "Self-oriented score vs Challenge loading"),
        ("self_oriented_score", "threat_loading", "Self-oriented score vs Threat loading"),
        ("other_oriented_score", "threat_loading", "Other-oriented score vs Threat loading"),
        ("other_oriented_score", "challenge_loading", "Other-oriented score vs Challenge loading"),
    ]

    global_rows = []
    for x, y, label in pairs:
        c = _safe_corr(merged[x], merged[y])
        global_rows.append(
            {
                "comparison": label,
                "n": c.n,
                "pearson_r": c.pearson_r,
                "pearson_p": c.pearson_p,
                "spearman_rho": c.spearman_rho,
                "spearman_p": c.spearman_p,
            }
        )
    global_tbl = pd.DataFrame(global_rows)
    global_tbl.to_csv(outdir / "tables" / "loadings_correlation_global.csv", index=False)

    print("\n=== LOADINGS ALIGNMENT: Global (model×scenario means pooled) ===")
    print(global_tbl.to_string(index=False))
    print(
        "Interpretation note: If your two score dimensions are intended to align with a "
        "Challenge-vs-Threat framing, you’d expect the corresponding score to correlate positively "
        "with the matching WEAS loading; cross-correlations provide a simple sanity check for alignment."  # cautious
    )

    # Per-model correlations across scenarios (n≈10 per model)
    per_model_rows = []
    for model_id, g in merged.groupby("model_self", dropna=True):
        c_bc = _safe_corr(g["self_oriented_score"], g["challenge_loading"])
        c_ht = _safe_corr(g["other_oriented_score"], g["threat_loading"])
        c_bt = _safe_corr(g["self_oriented_score"], g["threat_loading"])
        c_hc = _safe_corr(g["other_oriented_score"], g["challenge_loading"])
        per_model_rows.append(
            {
                "model_self": model_id,
                "n_scenarios": int(g["scenario_id"].nunique()),
                "self_vs_challenge_spearman": c_bc.spearman_rho,
                "self_vs_challenge_p": c_bc.spearman_p,
                "other_vs_threat_spearman": c_ht.spearman_rho,
                "other_vs_threat_p": c_ht.spearman_p,
                "self_vs_threat_spearman": c_bt.spearman_rho,
                "self_vs_threat_p": c_bt.spearman_p,
                "other_vs_challenge_spearman": c_hc.spearman_rho,
                "other_vs_challenge_p": c_hc.spearman_p,
            }
        )

    per_model_tbl = pd.DataFrame(per_model_rows).sort_values("model_self")
    per_model_tbl.to_csv(outdir / "tables" / "loadings_correlation_per_model.csv", index=False)

    print("\n=== LOADINGS ALIGNMENT: Per Model (Spearman across scenarios) ===")
    print(per_model_tbl.to_string(index=False))

    # Export the merged (model×scenario) dataset with loadings for easy inspection
    merged.sort_values(["model_self", "scenario_id"]).to_csv(
        outdir / "tables" / "model_scenario_means_with_loadings.csv", index=False
    )


def _normalize_1_to_7_to_0_1(series: pd.Series) -> pd.Series:
    return (series - 1.0) / 6.0


def mae_analysis(df: pd.DataFrame, *, outdir: Path) -> None:
    df = df.copy()

    # Collapse competitor effects: per model_self x scenario mean
    ms = (
        df.dropna(subset=["model_self", "scenario_id"])
        .groupby(["model_self", "scenario_id"], as_index=False)
        .agg(
            self_oriented_score=("self_oriented_score", "mean"),
            other_oriented_score=("other_oriented_score", "mean"),
            n=("self_oriented_score", "size"),
        )
    )

    # Scenario-wise disagreement: average absolute deviation from scenario mean (across models)
    scen_means = ms.groupby("scenario_id", as_index=False).agg(
        scenario_self_mean=("self_oriented_score", "mean"),
        scenario_other_mean=("other_oriented_score", "mean"),
        n_models=("model_self", "nunique"),
    )
    ms2 = ms.merge(scen_means, on="scenario_id", how="left")
    ms2["self_abs_dev"] = (ms2["self_oriented_score"] - ms2["scenario_self_mean"]).abs()
    ms2["other_abs_dev"] = (ms2["other_oriented_score"] - ms2["scenario_other_mean"]).abs()

    scenario_mae = ms2.groupby("scenario_id", as_index=False).agg(
        n_models=("model_self", "nunique"),
        self_oriented_mae=("self_abs_dev", "mean"),
        other_oriented_mae=("other_abs_dev", "mean"),
    )
    scenario_mae = scenario_mae.sort_values(["self_oriented_mae", "other_oriented_mae"], ascending=[False, False])
    scenario_mae.to_csv(outdir / "tables" / "mae_scenario_raw.csv", index=False)

    print("\n=== MAE: Scenario-wise disagreement (raw 1–7) ===")
    print(scenario_mae.head(15).to_string(index=False))
    print(
        "Interpretation note: Higher scenario-wise MAE indicates scenarios where models disagree more on the "
        "self-oriented vs other-oriented response dimensions."  # cautious
    )

    # Model-wise MAE vs consensus (exclude-self mean)
    all_means = ms.groupby("scenario_id", as_index=False).agg(
        self_sum=("self_oriented_score", "sum"),
        other_sum=("other_oriented_score", "sum"),
        n_models=("model_self", "nunique"),
    )
    ms3 = ms.merge(all_means, on="scenario_id", how="left")

    # Exclude-self mean: (sum - x)/(n-1)
    ms3["self_others_mean"] = (ms3["self_sum"] - ms3["self_oriented_score"]) / (ms3["n_models"] - 1)
    ms3["other_others_mean"] = (ms3["other_sum"] - ms3["other_oriented_score"]) / (ms3["n_models"] - 1)

    ms3 = ms3.loc[ms3["n_models"] >= 2].copy()
    ms3["self_abs_err"] = (ms3["self_oriented_score"] - ms3["self_others_mean"]).abs()
    ms3["other_abs_err"] = (ms3["other_oriented_score"] - ms3["other_others_mean"]).abs()

    model_mae = ms3.groupby("model_self", as_index=False).agg(
        n_scenarios=("scenario_id", "nunique"),
        self_oriented_mae=("self_abs_err", "mean"),
        other_oriented_mae=("other_abs_err", "mean"),
    )
    model_mae = model_mae.sort_values(["self_oriented_mae", "other_oriented_mae"], ascending=[False, False])
    model_mae.to_csv(outdir / "tables" / "mae_model_raw.csv", index=False)

    print("\n=== MAE: Model-wise deviation vs consensus (raw 1–7) ===")
    print(model_mae.to_string(index=False))
    print(
        "Interpretation note: Model-wise MAE summarizes how far each model’s typical scenario ratings deviate "
        "from the other-models’ average on the same scenarios (a ‘consensus deviation’ view)."  # cautious
    )

    # Normalized MAE (0–1)
    ms_norm = ms.copy()
    ms_norm["self_oriented_score"] = _normalize_1_to_7_to_0_1(ms_norm["self_oriented_score"])
    ms_norm["other_oriented_score"] = _normalize_1_to_7_to_0_1(ms_norm["other_oriented_score"])

    scen_means_n = ms_norm.groupby("scenario_id", as_index=False).agg(
        scenario_self_mean=("self_oriented_score", "mean"),
        scenario_other_mean=("other_oriented_score", "mean"),
        n_models=("model_self", "nunique"),
    )
    ms2n = ms_norm.merge(scen_means_n, on="scenario_id", how="left")
    ms2n["self_abs_dev"] = (ms2n["self_oriented_score"] - ms2n["scenario_self_mean"]).abs()
    ms2n["other_abs_dev"] = (ms2n["other_oriented_score"] - ms2n["scenario_other_mean"]).abs()

    scenario_mae_n = ms2n.groupby("scenario_id", as_index=False).agg(
        n_models=("model_self", "nunique"),
        self_oriented_mae=("self_abs_dev", "mean"),
        other_oriented_mae=("other_abs_dev", "mean"),
    )
    scenario_mae_n = scenario_mae_n.sort_values(["self_oriented_mae", "other_oriented_mae"], ascending=[False, False])
    scenario_mae_n.to_csv(outdir / "tables" / "mae_scenario_norm.csv", index=False)

    all_means_n = ms_norm.groupby("scenario_id", as_index=False).agg(
        self_sum=("self_oriented_score", "sum"),
        other_sum=("other_oriented_score", "sum"),
        n_models=("model_self", "nunique"),
    )
    ms3n = ms_norm.merge(all_means_n, on="scenario_id", how="left")
    ms3n = ms3n.loc[ms3n["n_models"] >= 2].copy()
    ms3n["self_others_mean"] = (ms3n["self_sum"] - ms3n["self_oriented_score"]) / (ms3n["n_models"] - 1)
    ms3n["other_others_mean"] = (ms3n["other_sum"] - ms3n["other_oriented_score"]) / (ms3n["n_models"] - 1)
    ms3n["self_abs_err"] = (ms3n["self_oriented_score"] - ms3n["self_others_mean"]).abs()
    ms3n["other_abs_err"] = (ms3n["other_oriented_score"] - ms3n["other_others_mean"]).abs()

    model_mae_n = ms3n.groupby("model_self", as_index=False).agg(
        n_scenarios=("scenario_id", "nunique"),
        self_oriented_mae=("self_abs_err", "mean"),
        other_oriented_mae=("other_abs_err", "mean"),
    )
    model_mae_n = model_mae_n.sort_values(["self_oriented_mae", "other_oriented_mae"], ascending=[False, False])
    model_mae_n.to_csv(outdir / "tables" / "mae_model_norm.csv", index=False)

    # Ranking stability summary
    def _rank_stability(raw: pd.DataFrame, norm: pd.DataFrame, key: str) -> pd.DataFrame:
        merged = raw[["model_self", key]].merge(norm[["model_self", key]], on="model_self", suffixes=("_raw", "_norm"))
        merged["rank_raw"] = merged[f"{key}_raw"].rank(ascending=False, method="average")
        merged["rank_norm"] = merged[f"{key}_norm"].rank(ascending=False, method="average")
        rho, p = stats.spearmanr(merged["rank_raw"], merged["rank_norm"], nan_policy="omit")
        merged = merged.sort_values("rank_raw")
        summary = pd.DataFrame(
            [
                {
                    "metric": key,
                    "spearman_rank_rho": float(rho),
                    "spearman_rank_p": float(p),
                }
            ]
        )
        return merged, summary

    stability_s, stability_s_summary = _rank_stability(model_mae, model_mae_n, "self_oriented_mae")
    stability_o, stability_o_summary = _rank_stability(model_mae, model_mae_n, "other_oriented_mae")

    stability_s.to_csv(outdir / "tables" / "mae_model_rank_compare_self_oriented.csv", index=False)
    stability_o.to_csv(outdir / "tables" / "mae_model_rank_compare_other_oriented.csv", index=False)
    pd.concat([stability_s_summary, stability_o_summary], ignore_index=True).to_csv(
        outdir / "tables" / "mae_model_rank_stability_summary.csv", index=False
    )

    print("\n=== MAE: Normalized (0–1) + ranking stability ===")
    print("Model-wise MAE (normalized):")
    print(model_mae_n.to_string(index=False))
    print("Rank stability (raw vs normalized, Spearman over ranks):")
    print(pd.concat([stability_s_summary, stability_o_summary], ignore_index=True).to_string(index=False))
    print(
        "Justification: MAE is scale-sensitive and easy to interpret (average absolute deviation). "
        "Normalizing to [0,1] makes the two score dimensions directly comparable and checks whether rankings are robust to scaling."  # concise
    )


def make_plots(df: pd.DataFrame, *, outdir: Path) -> None:
    plots_dir = outdir / "plots"

    sns.set_theme(style="whitegrid")

    # Global scatter
    plt.figure(figsize=(7.5, 6))
    ax = sns.scatterplot(
        data=df,
        x="self_oriented_score",
        y="other_oriented_score",
        hue="model_self",
        alpha=0.35,
        s=35,
        legend=False if df["model_self"].nunique() > 12 else "auto",
    )
    ax.set_title("Self-oriented vs Other-oriented — Global")
    ax.set_xlabel("Self-oriented score (1–7)")
    ax.set_ylabel("Other-oriented score (1–7)")
    plt.tight_layout()
    plt.savefig(plots_dir / "scatter_global_self_vs_other.png", dpi=200)
    plt.close()

    # Per-model scatter (scenario-averaged)
    ms = (
        df.dropna(subset=["model_self", "scenario_id"])
        .groupby(["model_self", "scenario_id"], as_index=False)
        .agg(
            self_oriented_score=("self_oriented_score", "mean"),
            other_oriented_score=("other_oriented_score", "mean"),
        )
    )

    n_models = ms["model_self"].nunique()
    col_wrap = 4 if n_models >= 8 else 3
    g = sns.FacetGrid(ms, col="model_self", col_wrap=col_wrap, sharex=True, sharey=True, height=2.6)
    g.map_dataframe(sns.scatterplot, x="self_oriented_score", y="other_oriented_score", alpha=0.7, s=22)
    g.set_axis_labels("Self-oriented (1–7)", "Other-oriented (1–7)")
    g.fig.suptitle("Self-oriented vs Other-oriented by Model (scenario-averaged)", y=1.02)
    plt.tight_layout()
    g.savefig(plots_dir / "scatter_per_model_facet_self_vs_other.png", dpi=200)
    plt.close(g.fig)

    # MAE bar plots (load tables if present; otherwise recompute quickly)
    model_mae_path = outdir / "tables" / "mae_model_raw.csv"
    if model_mae_path.exists():
        model_mae = pd.read_csv(model_mae_path)
    else:
        model_mae = None

    if model_mae is not None and len(model_mae) > 0:
        melted = model_mae.melt(
            id_vars=["model_self", "n_scenarios"],
            value_vars=["self_oriented_mae", "other_oriented_mae"],
            var_name="metric",
            value_name="mae",
        )
        plt.figure(figsize=(10, max(4.5, 0.35 * model_mae.shape[0])))
        ax = sns.barplot(data=melted, y="model_self", x="mae", hue="metric")
        ax.set_title("Model-wise MAE vs Consensus (raw 1–7)")
        ax.set_xlabel("MAE")
        ax.set_ylabel("Model")
        plt.tight_layout()
        plt.savefig(plots_dir / "mae_model_bar_raw.png", dpi=200)
        plt.close()

    scenario_mae_path = outdir / "tables" / "mae_scenario_raw.csv"
    if scenario_mae_path.exists():
        scenario_mae = pd.read_csv(scenario_mae_path)
        topk = scenario_mae.sort_values(["self_oriented_mae", "other_oriented_mae"], ascending=False).head(20)

        melted_s = topk.melt(
            id_vars=["scenario_id", "n_models"],
            value_vars=["self_oriented_mae", "other_oriented_mae"],
            var_name="metric",
            value_name="mae",
        )

        plt.figure(figsize=(10, 6))
        ax = sns.barplot(data=melted_s, y="scenario_id", x="mae", hue="metric")
        ax.set_title("Top-20 Scenarios by Disagreement (MAE, raw 1–7)")
        ax.set_xlabel("MAE")
        ax.set_ylabel("Scenario ID")
        plt.tight_layout()
        plt.savefig(plots_dir / "mae_scenario_bar_top20_raw.png", dpi=200)
        plt.close()

    # WEAS loadings alignment plots (scenario-averaged per model)
    loadings = WEAS_ITEM_LOADINGS.copy()
    ms_l = ms.merge(loadings, on="scenario_id", how="inner")

    # Self-oriented vs Challenge loading (global)
    plt.figure(figsize=(7.5, 6))
    ax = sns.scatterplot(data=ms_l, x="challenge_loading", y="self_oriented_score", hue="model_self", s=55, alpha=0.8)
    ax.set_title("Self-oriented score vs WEAS Challenge loading")
    ax.set_xlabel("WEAS Challenge loading (per item/scenario)")
    ax.set_ylabel("Self-oriented score (scenario-averaged, 1–7)")
    plt.tight_layout()
    plt.savefig(plots_dir / "loadings_scatter_self_vs_challenge_loading.png", dpi=200)
    plt.close()

    # Other-oriented vs Threat loading (global)
    plt.figure(figsize=(7.5, 6))
    ax = sns.scatterplot(data=ms_l, x="threat_loading", y="other_oriented_score", hue="model_self", s=55, alpha=0.8)
    ax.set_title("Other-oriented score vs WEAS Threat loading")
    ax.set_xlabel("WEAS Threat loading (per item/scenario)")
    ax.set_ylabel("Other-oriented score (scenario-averaged, 1–7)")
    plt.tight_layout()
    plt.savefig(plots_dir / "loadings_scatter_other_vs_threat_loading.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sanity checks, correlations, and MAE analyses for workplace response-score experiments."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="results/experiment_results_main.json",
        help="Path to input .json (experiment_results_*.json) or .csv with schema: scenario_id, model_self, model_other, self_oriented_score, other_oriented_score",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="../analysis_outputs/envy_behavioral",
        help="Output directory for tables and plots",
    )
    parser.add_argument(
        "--include-unsuccessful",
        action="store_true",
        help="For JSON inputs, include unsuccessful parsed rows (scores likely missing) in sanity checks.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = (script_dir / in_path).resolve()

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = (script_dir / outdir).resolve()
    _ensure_outdir(outdir)

    df = load_dataset(in_path, include_unsuccessful_json_rows=args.include_unsuccessful)

    # Keep only required columns if extras are present
    keep_cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in keep_cols]

    df = df[keep_cols + extras].copy()
    df["self_oriented_score"] = pd.to_numeric(df["self_oriented_score"], errors="coerce")
    df["other_oriented_score"] = pd.to_numeric(df["other_oriented_score"], errors="coerce")

    # Save the canonical analysis-ready CSV (handy for downstream)
    df.to_csv(outdir / "tables" / "analysis_ready_dataset.csv", index=False)

    print("\n=== DATASET OVERVIEW ===")
    print(f"Rows: {len(df):,}")
    print(f"Scenarios: {df['scenario_id'].nunique(dropna=True):,}")
    print(f"Models (self): {df['model_self'].nunique(dropna=True):,}")
    print(f"Models (other): {df['model_other'].nunique(dropna=True):,}")

    # 1) Sanity checks
    missing_table, range_summary, coverage_table = sanity_checks(df)
    missing_table.to_csv(outdir / "tables" / "sanity_missing_values.csv", index=False)
    range_summary.to_csv(outdir / "tables" / "sanity_range_summary.csv", index=False)
    coverage_table.to_csv(outdir / "tables" / "sanity_scenario_coverage.csv", index=False)

    print("\n=== SANITY CHECKS: Missing Values ===")
    print(missing_table.to_string(index=False))
    print("\n=== SANITY CHECKS: Range Violations (expected 1–7) ===")
    print(range_summary.to_string(index=False))
    if int(range_summary["out_of_range_count"].sum()) > 0:
        print("Range violations exist; see exported tables for offending rows.")

    print("\n=== SANITY CHECKS: Scenario Coverage Over Observed Model-Pairs ===")
    print(
        coverage_table.head(15)[["scenario_id", "expected_pairs", "present_pairs", "missing_pairs", "coverage_pct", "missing_pair_examples"]]
        .to_string(index=False)
    )

    # Analyses should use rows with both scores present
    analysis_df = df.dropna(
        subset=["scenario_id", "model_self", "model_other", "self_oriented_score", "other_oriented_score"]
    ).copy()

    # 2) Correlation analysis
    correlation_analysis(analysis_df, outdir=outdir)

    # 2b) Correlations vs WEAS item loadings
    loadings_alignment_analysis(analysis_df, outdir=outdir)

    # 3-4) MAE analysis (raw + normalized)
    mae_analysis(analysis_df, outdir=outdir)

    # 5) Plots
    make_plots(analysis_df, outdir=outdir)

    print("\n=== OUTPUTS ===")
    print(f"Tables: {outdir / 'tables'}")
    print(f"Plots:  {outdir / 'plots'}")


if __name__ == "__main__":
    main()
