#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce every table (and the numbers behind every figure) from the
de-identified store-month concession panel.

Usage
-----
    python src/run_analysis.py \\
        --input data/store_month_panel_deidentified.csv \\
        --outdir outputs

This script starts from the store-month panel (5,012 rows) rather than the
raw POS-week extract (148,305 rows), because only the store-month panel is
distributed in this repository (see README.md, "Data and de-identification").
Everything downstream of store-month aggregation -- the positive-activity
filter, the log double-margin decomposition, the two-way clustered HDFE
regressions, the deterministic stress-path construction, and the five-way
contract simulation -- runs unmodified from the original analysis code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_core as core


def load_store_month(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ym"] = pd.to_datetime(df["ym"])
    return df


def make_sample_summary(store_month: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """Sample-construction summary (Table 1 / Figure 2).

    The two raw-level rows (148,305 POS-week records and 93,361 main-industry
    observations) are carried over as reported values from the manuscript
    rather than recomputed, since the raw POS-week extract is not
    redistributed here; every row from "Store-month observations" onward is
    recomputed directly from the de-identified panel shipped in this repo.
    """
    positive_activity = store_month.loc[
        (store_month["sales"] > 0)
        & (store_month["transactions"] > 0)
        & np.isfinite(store_month["avg_ticket"])
        & (store_month["avg_ticket"] > 0)
    ]
    return pd.DataFrame(
        [
            {"item": "Raw observations (reported, not recomputed here)", "value": 148305},
            {"item": "Main-industry observations, 2018-May 2022 (reported, not recomputed here)", "value": 93361},
            {"item": "Store-month observations", "value": len(store_month)},
            {"item": "Positive-sales-and-transaction store-months", "value": len(positive_activity)},
            {"item": "Regression sample", "value": f"{len(reg)} store-months"},
            {"item": "Stores in regression sample", "value": reg["store_id"].nunique()},
            {"item": "Baseline period", "value": "2018-2019"},
            {"item": "Shock/recovery period", "value": "January 2020-May 2022"},
        ]
    )


def validate_reproduction(
    store_month: pd.DataFrame,
    reg: pd.DataFrame,
    year_indices: pd.DataFrame,
    risk_params: pd.DataFrame,
    model_w: pd.DataFrame,
) -> pd.DataFrame:
    """Check headline manuscript numbers against this run's output."""
    checks = []

    def add(name: str, actual: float, expected: float, tolerance: float = 5e-4) -> None:
        checks.append(
            {
                "check": name,
                "actual": actual,
                "expected": expected,
                "absolute_difference": abs(float(actual) - float(expected)),
                "passed": abs(float(actual) - float(expected)) <= tolerance,
            }
        )

    positive_activity = store_month.loc[(store_month["sales"] > 0) & (store_month["transactions"] > 0)]
    add("Store-month observations", len(store_month), 5012, 0)
    add("Positive-activity store-months", len(positive_activity), 4990, 0)
    add("Regression sample", len(reg), 3426, 0)
    add("Stores in regression sample", reg["store_id"].nunique(), 113, 0)

    expected_year = {
        ("\uba74\uc138\uc810\uc5c5", 2020): (-2.889, 0.747, 0.056),
        ("\uc2dd\uc74c\ub8cc\uc5c5", 2020): (-0.642, 0.127, 0.526),
        ("\ud310\ub9e4\uc5c5", 2022): (0.011, 0.130, 1.011),
    }
    for key, (b, se, idx) in expected_year.items():
        r = year_indices.loc[(year_indices["industry"] == key[0]) & (year_indices["year"] == key[1])].iloc[0]
        add(f"{key} sales coefficient", r["coef_sales"], b, 5e-4)
        add(f"{key} sales clustered SE", r["se_sales"], se, 5e-4)
        add(f"{key} sales index", r["idx_sales"], idx, 5e-4)

    expected_risk = {
        "\uba74\uc138\uc810\uc5c5": (0.034, 0.008, 52894.494, 336.544, 75.854),
        "\uc2dd\uc74c\ub8cc\uc5c5": (0.650, 0.039, 1.032, 1.032, 1.032),
        "\ud310\ub9e4\uc5c5": (0.826, 0.064, 0.791, 0.791, 0.791),
    }
    for industry, expected in expected_risk.items():
        r = risk_params.loc[risk_params["industry"] == industry].iloc[0]
        for col, value in zip(["mu_s_hdfe", "var_s_hdfe", "zeta_hdfe", "zeta_0p05", "zeta_0p10"], expected):
            add(f"{industry} {col}", r[col], value, 5e-4)

    expected_w = {
        ("\uba74\uc138\uc810\uc5c5", "Balanced weights"): 0.987,
        ("\uba74\uc138\uc810\uc5c5", "Tenant-protection weight"): 0.994,
        ("\uc2dd\uc74c\ub8cc\uc5c5", "Balanced weights"): 0.637,
        ("\ud310\ub9e4\uc5c5", "Balanced weights"): 0.722,
    }
    for key, expected in expected_w.items():
        r = model_w.loc[(model_w["industry"] == key[0]) & (model_w["scenario"] == key[1])].iloc[0]
        add(f"{key} w_star", r["w_star_clipped"], expected, 5e-4)

    return pd.DataFrame(checks)


def write_outputs(
    outdir: Path,
    store_month: pd.DataFrame,
    reg: pd.DataFrame,
    year_indices: pd.DataFrame,
    monthly_indices: pd.DataFrame,
    risk_params: pd.DataFrame,
    tail_robust: pd.DataFrame,
    rent_baseline: pd.DataFrame,
    policy_constraints: pd.DataFrame,
    model_w: pd.DataFrame,
) -> None:
    tables = outdir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    sample_summary = make_sample_summary(store_month, reg)
    table3_paper = core._paper_table3(risk_params)
    table6_paper = core._paper_table6(model_w)
    reproduction_checks = validate_reproduction(store_month, reg, year_indices, risk_params, model_w)

    sample_summary.to_csv(tables / "table1_sample_summary.csv", index=False, encoding="utf-8-sig")
    year_indices.to_csv(tables / "table2_hdfe_year_indices.csv", index=False, encoding="utf-8-sig")
    table3_paper.to_csv(tables / "table3_contract_risk_parameters.csv", index=False, encoding="utf-8-sig")
    tail_robust.to_csv(tables / "table3a_tail_robust_burden_risk.csv", index=False, encoding="utf-8-sig")
    rent_baseline.to_csv(tables / "table4_normal_period_rent_burden.csv", index=False, encoding="utf-8-sig")
    policy_constraints.to_csv(tables / "table5_policy_constraints.csv", index=False, encoding="utf-8-sig")
    table6_paper.to_csv(tables / "table6_model_implied_revenue_linked_share.csv", index=False, encoding="utf-8-sig")
    reproduction_checks.to_csv(tables / "reproduction_checks.csv", index=False, encoding="utf-8-sig")

    print(reproduction_checks.to_string(index=False))
    n_failed = int((~reproduction_checks["passed"]).sum())
    print(f"\n{n_failed} / {len(reproduction_checks)} checks failed.")


def run(input_path: Path, outdir: Path) -> None:
    store_month = load_store_month(input_path)
    reg = core.construct_regression_sample(store_month)
    year_indices = core.estimate_shock_indices(reg, shock_type="year")
    monthly_indices = core.estimate_shock_indices(reg, shock_type="month")
    risk_params = core.compute_contract_risk_parameters(monthly_indices)
    tail_robust = core.compute_tail_robust_burden_risk(monthly_indices)
    rent_baseline, _ = core.compute_rent_baseline(store_month)
    policy_constraints = core.compute_policy_constraints(year_indices, burden_cap=1.5, revenue_floor=0.8)
    model_w = core.compute_model_implied_w(risk_params)
    write_outputs(
        outdir,
        store_month,
        reg,
        year_indices,
        monthly_indices,
        risk_params,
        tail_robust,
        rent_baseline,
        policy_constraints,
        model_w,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the airport concession rent-design analysis.")
    parser.add_argument("--input", type=Path, default=Path("data/store_month_panel_deidentified.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run(args.input, args.outdir)
    print(f"\nDone. Outputs written to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
