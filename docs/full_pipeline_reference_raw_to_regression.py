#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

MAIN_INDUSTRIES = ["면세점업", "식음료업", "판매업"]
INDUSTRY_LABELS = {"면세점업": "Duty-free", "식음료업": "F&B", "판매업": "Retail"}
BASELINE_YEARS = [2018, 2019]
POST_YEARS = [2020, 2021, 2022]
STORE_ID_COLUMNS = [
    "공항",
    "고객번호",
    "계약번호",
    "상호명또는사용목적",
    "업종구분",
    "층",
    "국제선국내선구분",
    "일반격리구분",
]


def parse_yyyymmdd(series: pd.Series) -> pd.Series:
    """Parse Excel-loaded YYYYMMDD values into pandas datetime."""
    cleaned = series.astype(str).str.replace(".0", "", regex=False).str.strip()
    cleaned = cleaned.replace({"nan": np.nan, "NaT": np.nan, "None": np.nan})
    return pd.to_datetime(cleaned, format="%Y%m%d", errors="coerce")


def read_raw_data(raw_path: Path, sheet_name: str = "Data") -> pd.DataFrame:
    """Read and minimally clean the raw POS-week sheet."""
    df = pd.read_excel(raw_path, sheet_name=sheet_name)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()

    for col in ["주간시작일자", "임대시작일자", "임대종료일자"]:
        if col in df.columns:
            df[col] = parse_yyyymmdd(df[col])

    df["year"] = df["주간시작일자"].dt.year
    df["month"] = df["주간시작일자"].dt.month
    df["ym"] = df["주간시작일자"].values.astype("datetime64[M]")
    df["year_month"] = df["ym"].dt.strftime("%Y-%m")

    for col in ["SUM(TOT_AMT)", "SUM(건수)", "면적", "년간임대비용"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def construct_store_month(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate POS-week rows to store-month observations."""
    df = raw.loc[
        raw["업종구분"].isin(MAIN_INDUSTRIES) & raw["year"].between(2018, 2022)
    ].copy()
    df["store_id"] = df[STORE_ID_COLUMNS].astype(str).agg("|".join, axis=1)

    store_month = (
        df.groupby(["store_id", "ym"], as_index=False)
        .agg(
            airport=("공항", "first"),
            customer_id=("고객번호", "first"),
            contract_id=("계약번호", "first"),
            business_name=("사업자명", "first"),
            store_name=("상호명또는사용목적", "first"),
            industry=("업종구분", "first"),
            floor=("층", "first"),
            domestic_international=("국제선국내선구분", "first"),
            landside_airside=("일반격리구분", "first"),
            bid_type=("입찰구분", "first"),
            area=("면적", "first"),
            annual_rent=("년간임대비용", "first"),
            sales=("SUM(TOT_AMT)", "sum"),
            transactions=("SUM(건수)", "sum"),
        )
        .sort_values(["store_id", "ym"])
        .reset_index(drop=True)
    )

    store_month["year"] = store_month["ym"].dt.year
    store_month["month"] = store_month["ym"].dt.month
    store_month["year_month"] = store_month["ym"].dt.strftime("%Y-%m")
    store_month["monthly_rent"] = store_month["annual_rent"] / 12.0
    store_month["avg_ticket"] = store_month["sales"] / store_month["transactions"].replace(0, np.nan)
    return store_month


def construct_regression_sample(store_month: pd.DataFrame) -> pd.DataFrame:
    """Create the positive-sales, positive-transaction sample for log decomposition."""
    pos = store_month.loc[
        (store_month["sales"] > 0)
        & (store_month["transactions"] > 0)
        & np.isfinite(store_month["avg_ticket"])
        & (store_month["avg_ticket"] > 0)
    ].copy()

    baseline_stores = set(pos.loc[pos["year"].isin(BASELINE_YEARS)].groupby("store_id").size().index)
    post_stores = set(pos.loc[pos["year"].isin(POST_YEARS)].groupby("store_id").size().index)
    keep_stores = baseline_stores & post_stores

    reg = pos.loc[pos["store_id"].isin(keep_stores)].copy()
    reg["ln_sales"] = np.log(reg["sales"])
    reg["ln_transactions"] = np.log(reg["transactions"])
    reg["ln_avg_ticket"] = np.log(reg["avg_ticket"])
    return reg


def _demean_by_group(matrix: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Subtract group means from a dense matrix."""
    out = matrix.copy()
    df = pd.DataFrame(out)
    df["_g"] = codes
    means = df.groupby("_g").transform("mean").iloc[:, : matrix.shape[1]].to_numpy()
    return out - means


def residualize_two_way(matrix: np.ndarray, group1: pd.Series, group2: pd.Series, tol: float = 1e-10) -> np.ndarray:
    """Residualize columns with respect to two sets of fixed effects.

    This implements Frisch-Waugh-Lovell using iterative demeaning. It reproduces
    OLS coefficients from a full dummy-variable regression with store and
    month-of-year fixed effects, while being much faster and avoiding huge formula
    strings.
    """
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    res = mat - mat.mean(axis=0, keepdims=True)
    codes1 = pd.Categorical(group1).codes
    codes2 = pd.Categorical(group2).codes
    for _ in range(100):
        old = res.copy()
        res = _demean_by_group(res, codes1)
        res = _demean_by_group(res, codes2)
        if np.max(np.abs(res - old)) < tol:
            break
    return res


def normal_p_value(z: np.ndarray) -> np.ndarray:
    """Two-sided normal p-value using math.erfc, vectorized."""
    return np.vectorize(lambda x: math.erfc(abs(float(x)) / math.sqrt(2.0)))(z)


def _effective_full_design_rank(
    D: pd.DataFrame,
    store_fe: pd.Series,
    month_fe: pd.Series,
) -> int:
    """Return the rank of the shock regressors plus the absorbed fixed effects.

    The two-way cluster small-sample correction used by HDFE estimators counts
    absorbed fixed-effect degrees of freedom. Computing the rank of the compact
    full design reproduces that correction exactly for this analysis.
    """
    store_dummies = pd.get_dummies(pd.Categorical(store_fe), dtype=float).to_numpy()
    month_dummies = pd.get_dummies(pd.Categorical(month_fe), dtype=float).to_numpy()
    full_design = np.column_stack([D.to_numpy(dtype=float), store_dummies, month_dummies])
    return int(np.linalg.matrix_rank(full_design))


def _cluster_covariance_component(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_codes: np.ndarray,
    bread: np.ndarray,
    effective_rank: int,
) -> np.ndarray:
    """Compute one CR1 cluster-robust covariance component."""
    codes = np.asarray(cluster_codes, dtype=int)
    valid = codes >= 0
    if not np.all(valid):
        X = X[valid]
        residuals = residuals[valid]
        codes = codes[valid]

    n, k = X.shape
    unique_codes, inverse = np.unique(codes, return_inverse=True)
    g = len(unique_codes)
    if g <= 1:
        raise ValueError("Cluster-robust covariance requires at least two clusters.")
    if n <= effective_rank:
        raise ValueError("Effective parameter rank must be smaller than sample size.")

    score_by_cluster = np.zeros((g, k), dtype=float)
    np.add.at(score_by_cluster, inverse, X * residuals[:, None])
    meat = score_by_cluster.T @ score_by_cluster

    # CR1 finite-sample correction. effective_rank includes absorbed FEs.
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - effective_rank))
    return correction * bread @ meat @ bread


def two_way_clustered_covariance(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster1: pd.Series,
    cluster2: pd.Series,
    effective_rank: int,
) -> np.ndarray:
    """Cameron-Gelbach-Miller two-way clustered covariance matrix.

    V = V(cluster1) + V(cluster2) - V(cluster1 x cluster2).
    """
    X = np.asarray(X, dtype=float)
    residuals = np.asarray(residuals, dtype=float).reshape(-1)
    bread = np.linalg.pinv(X.T @ X)

    c1 = pd.Categorical(cluster1).codes
    c2 = pd.Categorical(cluster2).codes
    interaction = pd.MultiIndex.from_arrays(
        [pd.Series(cluster1).astype(str), pd.Series(cluster2).astype(str)]
    )
    c12 = pd.factorize(interaction, sort=False)[0]

    cov1 = _cluster_covariance_component(X, residuals, c1, bread, effective_rank)
    cov2 = _cluster_covariance_component(X, residuals, c2, bread, effective_rank)
    cov12 = _cluster_covariance_component(X, residuals, c12, bread, effective_rank)
    cov = cov1 + cov2 - cov12
    return (cov + cov.T) / 2.0


def fit_fwl_ols(
    y: pd.Series,
    D: pd.DataFrame,
    store_fe: pd.Series,
    month_fe: pd.Series,
    year_month_cluster: pd.Series,
    effective_rank: int,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Run FWL OLS with store and month-of-year FEs and two-way clustered SEs.

    Standard errors are clustered by store and year-month. The finite-sample
    correction counts the absorbed fixed-effect rank, matching the paper's HDFE
    inference rather than an HC1 covariance estimator.
    """
    y_res = residualize_two_way(y.to_numpy(), store_fe, month_fe).reshape(-1)
    X_res = residualize_two_way(D.to_numpy(), store_fe, month_fe)

    coef = np.linalg.lstsq(X_res, y_res, rcond=None)[0]
    fitted = X_res @ coef
    resid = y_res - fitted
    cov = two_way_clustered_covariance(
        X_res,
        resid,
        cluster1=store_fe,
        cluster2=year_month_cluster,
        effective_rank=effective_rank,
    )
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z = np.divide(coef, se, out=np.full_like(coef, np.nan), where=se > 0)
    pvals = normal_p_value(z)
    return (
        pd.Series(coef, index=D.columns),
        pd.Series(se, index=D.columns),
        pd.Series(pvals, index=D.columns),
    )

def estimate_shock_indices(reg: pd.DataFrame, shock_type: str = "year") -> pd.DataFrame:
    """Estimate HDFE stress indices by industry-year or industry-month."""
    if shock_type not in {"year", "month"}:
        raise ValueError("shock_type must be 'year' or 'month'.")

    reg = reg.copy()
    if shock_type == "year":
        reg["shock_key"] = np.where(
            reg["year"].isin(POST_YEARS),
            reg["industry"] + "_" + reg["year"].astype(str),
            "baseline",
        )
        shock_levels = [f"{g}_{y}" for g in MAIN_INDUSTRIES for y in POST_YEARS]
        shock_col = "shock_key"

        def parse(key: str) -> Tuple[str, int, str | None, int | None]:
            industry, year = key.rsplit("_", 1)
            return industry, int(year), None, None

    else:
        post_months = sorted(reg.loc[reg["year"].isin(POST_YEARS), "year_month"].unique())
        reg["shock_mkey"] = np.where(
            reg["year"].isin(POST_YEARS),
            reg["industry"] + "_" + reg["year_month"],
            "baseline",
        )
        shock_levels = [f"{g}_{ym}" for g in MAIN_INDUSTRIES for ym in post_months]
        shock_col = "shock_mkey"

        def parse(key: str) -> Tuple[str, int, str, int]:
            industry, ym = key.rsplit("_", 1)
            return industry, int(ym[:4]), ym, int(ym[-2:])

    D = pd.get_dummies(reg[shock_col], dtype=float).reindex(columns=shock_levels, fill_value=0.0)
    effective_rank = _effective_full_design_rank(D, reg["store_id"], reg["month"])
    outcomes = {
        "sales": "ln_sales",
        "transactions": "ln_transactions",
        "avg_ticket": "ln_avg_ticket",
    }
    results = {}
    for label, ycol in outcomes.items():
        results[label] = fit_fwl_ols(
            reg[ycol],
            D,
            reg["store_id"],
            reg["month"],
            reg["year_month"],
            effective_rank,
        )

    rows = []
    for key in shock_levels:
        industry, year, ym, month = parse(key)
        row = {
            "industry": industry,
            "industry_label": INDUSTRY_LABELS.get(industry, industry),
            "year": year,
            "effective_parameter_rank": effective_rank,
        }
        if shock_type == "month":
            row["ym"] = ym
            row["month"] = month
        for label in outcomes:
            coef, se, pval = results[label]
            b = float(coef[key])
            s = float(se[key])
            p = float(pval[key])
            row[f"coef_{label}"] = b
            row[f"se_{label}"] = s
            row[f"p_{label}"] = p
            row[f"idx_{label}"] = float(np.exp(b))
            row[f"idx_ci_lower_{label}"] = float(np.exp(b - 1.96 * s))
            row[f"idx_ci_upper_{label}"] = float(np.exp(b + 1.96 * s))
            row[f"stars_{label}"] = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        row["decomp_error"] = row["coef_sales"] - row["coef_transactions"] - row["coef_avg_ticket"]
        rows.append(row)

    out = pd.DataFrame(rows)
    lead = ["industry", "industry_label"]
    if shock_type == "month":
        lead += ["ym", "year", "month"]
    else:
        lead += ["year"]
    remainder = [c for c in out.columns if c not in lead]
    return out[lead + remainder]

def compute_contract_risk_parameters(monthly_indices: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic HDFE stress-path parameters for contract simulation."""
    rows = []
    for industry, sub in monthly_indices.groupby("industry", sort=False):
        s = sub["idx_sales"].astype(float).to_numpy()
        log_s = np.log(sub["idx_sales"].astype(float).to_numpy())
        log_q = np.log(sub["idx_transactions"].astype(float).to_numpy())
        log_a = np.log(sub["idx_avg_ticket"].astype(float).to_numpy())
        var_log_s = np.var(log_s, ddof=0)
        var_log_q = np.var(log_q, ddof=0)
        var_log_a = np.var(log_a, ddof=0)
        cov_log_qa = np.cov(log_q, log_a, ddof=0)[0, 1]
        rows.append(
            {
                "industry": industry,
                "industry_label": INDUSTRY_LABELS.get(industry, industry),
                "months": len(sub),
                "mu_s_hdfe": np.mean(s),
                "var_s_hdfe": np.var(s, ddof=0),
                "zeta_hdfe": np.mean(((1.0 / s) - 1.0) ** 2),
                "zeta_0p05": np.mean(((1.0 / np.maximum(s, 0.05)) - 1.0) ** 2),
                "zeta_0p10": np.mean(((1.0 / np.maximum(s, 0.10)) - 1.0) ** 2),
                "min_s_hdfe": np.min(s),
                "max_s_hdfe": np.max(s),
                "var_log_s": var_log_s,
                "var_log_q": var_log_q,
                "var_log_a": var_log_a,
                "cov_log_q_a": cov_log_qa,
                "var_share_Q": var_log_q / var_log_s if var_log_s != 0 else np.nan,
                "var_share_A": var_log_a / var_log_s if var_log_s != 0 else np.nan,
                "var_share_cov": (2 * cov_log_qa) / var_log_s if var_log_s != 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)

def compute_tail_robust_burden_risk(monthly_indices: pd.DataFrame) -> pd.DataFrame:
    """Compute lower-bounded burden-risk sensitivity and non-duty-free pooled risk."""
    all_groups = list(monthly_indices.groupby("industry", sort=False)) + [
        ("Non-duty-free pooled", monthly_indices.loc[monthly_indices["industry"].isin(["식음료업", "판매업"])]),
    ]
    rows = []
    for label, sub in all_groups:
        s = sub["idx_sales"].astype(float).to_numpy()
        rows.append(
            {
                "group": label,
                "months": len(sub),
                "mean_sales_index": np.mean(s),
                "sales_index_variance": np.var(s, ddof=0),
                "baseline_zeta": np.mean(((1.0 / s) - 1.0) ** 2),
                "zeta_0p05": np.mean(((1.0 / np.maximum(s, 0.05)) - 1.0) ** 2),
                "zeta_0p10": np.mean(((1.0 / np.maximum(s, 0.10)) - 1.0) ** 2),
            }
        )
    return pd.DataFrame(rows)


def compute_rent_baseline(store_month: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute normal-period rent-to-sales ratios using period-matched monthly rent."""
    baseline = (
        store_month.loc[store_month["year"].isin(BASELINE_YEARS)]
        .groupby(["store_id", "industry"], as_index=False)
        .agg(
            normal_monthly_sales=("sales", "mean"),
            annual_rent=("annual_rent", "first"),
            monthly_rent=("monthly_rent", "first"),
        )
    )
    baseline = baseline.loc[
        (baseline["normal_monthly_sales"] > 0) & (baseline["monthly_rent"] > 0)
    ].copy()
    baseline["rho_monthly"] = baseline["monthly_rent"] / baseline["normal_monthly_sales"]

    rows = []
    for industry, sub in baseline.groupby("industry", sort=False):
        r = sub["rho_monthly"].astype(float)
        rows.append(
            {
                "industry": industry,
                "industry_label": INDUSTRY_LABELS.get(industry, industry),
                "stores": sub["store_id"].nunique(),
                "median_rent_to_sales": r.median(),
                "p25": r.quantile(0.25),
                "p75": r.quantile(0.75),
                "mean": r.mean(),
            }
        )
    return pd.DataFrame(rows), baseline


def compute_policy_constraints(
    year_indices: pd.DataFrame,
    burden_cap: float = 1.5,
    revenue_floor: float = 0.8,
) -> pd.DataFrame:
    """Compute clipped feasible revenue-linked share interval under policy constraints."""
    rows = []
    for _, row in year_indices.iterrows():
        s = float(row["idx_sales"])
        if s < 1.0:
            w_l_raw = (1.0 / s - burden_cap) / (1.0 / s - 1.0)
        else:
            w_l_raw = 0.0
        if s < revenue_floor:
            w_u_raw = (1.0 - revenue_floor) / (1.0 - s)
        else:
            w_u_raw = 1.0
        w_lower = max(0.0, min(1.0, w_l_raw))
        w_upper = max(0.0, min(1.0, w_u_raw))
        rows.append(
            {
                "industry": row["industry"],
                "industry_label": INDUSTRY_LABELS.get(row["industry"], row["industry"]),
                "year": int(row["year"]),
                "period": "2022 Jan-May" if int(row["year"]) == 2022 else str(int(row["year"])),
                "sales_index": s,
                "minimum_revenue_linked_share_for_burden_cap": w_lower,
                "maximum_revenue_linked_share_for_revenue_floor": w_upper,
                "feasible_revenue_linked_share_exists": w_lower <= w_upper,
            }
        )
    return pd.DataFrame(rows)


def compute_model_implied_w(risk_params: pd.DataFrame) -> pd.DataFrame:
    """Compute scenario-based normalized revenue-linked shares.

    The paper's main simulation uses the 10-percent lower-bounded fixed-rent
    stress-path exposure zeta_0p10. The unbounded zeta is retained only as a
    sensitivity diagnostic and must not enter Table 6.
    """
    scenarios = [
        ("Balanced weights", 1.0, 1.0, 0.0),
        ("Tenant-protection weight", 1.0, 2.0, 0.0),
        ("Airport-revenue priority", 2.0, 1.0, 0.0),
        ("High composite effort-cost scenario", 1.0, 1.0, 0.5),
    ]
    rows = []
    for _, row in risk_params.iterrows():
        mu_exact = float(row["mu_s_hdfe"])
        var_exact = float(row["var_s_hdfe"])
        zeta_exact = float(row["zeta_0p10"])

        # Table 6 uses the three-decimal deterministic path summaries reported
        # in Table 3 as its stated scenario inputs. Keeping both exact and used
        # values in the audit output makes this rounding step transparent.
        mu_s = round(mu_exact, 3)
        var_s = round(var_exact, 3)
        zeta_used = round(zeta_exact, 3)

        for name, lambda_A, lambda_T, composite_effort_cost in scenarios:
            numerator = (mu_s - 1.0) + lambda_T * zeta_used
            denominator = lambda_A * var_s + lambda_T * zeta_used + composite_effort_cost
            w_unconstrained = numerator / denominator if denominator != 0 else np.nan
            w_star = min(1.0, max(0.0, w_unconstrained)) if np.isfinite(w_unconstrained) else np.nan

            exact_numerator = (mu_exact - 1.0) + lambda_T * zeta_exact
            exact_denominator = lambda_A * var_exact + lambda_T * zeta_exact + composite_effort_cost
            exact_w = exact_numerator / exact_denominator if exact_denominator != 0 else np.nan
            exact_w_clipped = min(1.0, max(0.0, exact_w)) if np.isfinite(exact_w) else np.nan

            rows.append(
                {
                    "industry": row["industry"],
                    "industry_label": INDUSTRY_LABELS.get(row["industry"], row["industry"]),
                    "scenario": name,
                    "lambda_A": lambda_A,
                    "lambda_T": lambda_T,
                    "composite_effort_cost": composite_effort_cost,
                    "mu_s_hdfe_exact": mu_exact,
                    "var_s_hdfe_exact": var_exact,
                    "fixed_rent_exposure_exact": zeta_exact,
                    "mu_s_hdfe_used_table3_3dp": mu_s,
                    "var_s_hdfe_used_table3_3dp": var_s,
                    "fixed_rent_exposure_used_table3_3dp": zeta_used,
                    "exposure_floor_epsilon": 0.10,
                    "w_unconstrained": w_unconstrained,
                    "w_star_clipped": w_star,
                    "w_star_exact_unrounded_inputs": exact_w_clipped,
                }
            )
    return pd.DataFrame(rows)

def make_sample_summary(raw: pd.DataFrame, store_month: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    main_rows = raw.loc[
        raw["업종구분"].isin(MAIN_INDUSTRIES) & raw["year"].between(2018, 2022)
    ]
    positive_activity = store_month.loc[
        (store_month["sales"] > 0)
        & (store_month["transactions"] > 0)
        & np.isfinite(store_month["avg_ticket"])
        & (store_month["avg_ticket"] > 0)
    ]
    return pd.DataFrame(
        [
            {"item": "Raw observations", "value": len(raw)},
            {"item": "Main-industry observations, 2018-May 2022", "value": len(main_rows)},
            {"item": "Store-month observations", "value": len(store_month)},
            {"item": "Positive-sales-and-transaction store-months", "value": len(positive_activity)},
            {"item": "Regression sample", "value": f"{len(reg)} store-months"},
            {"item": "Stores in regression sample", "value": reg["store_id"].nunique()},
            {"item": "Baseline period", "value": "2018-2019"},
            {"item": "Shock/recovery period", "value": "January 2020-May 2022"},
        ]
    )

def _paper_table3(risk_params: pd.DataFrame) -> pd.DataFrame:
    return risk_params[
        ["industry_label", "mu_s_hdfe", "var_s_hdfe", "zeta_0p10"]
    ].rename(
        columns={
            "industry_label": "Industry",
            "mu_s_hdfe": "Mean estimated stress-path index",
            "var_s_hdfe": "Time-path dispersion",
            "zeta_0p10": "Fixed-rent stress-path exposure (epsilon=0.10)",
        }
    )


def _paper_table6(model_w: pd.DataFrame) -> pd.DataFrame:
    scenario_order = [
        "Balanced weights",
        "Tenant-protection weight",
        "Airport-revenue priority",
        "High composite effort-cost scenario",
    ]
    out = model_w.pivot(index="industry_label", columns="scenario", values="w_star_clipped")
    out = out.reindex(index=["Duty-free", "F&B", "Retail"], columns=scenario_order)
    out.index.name = "Industry"
    return out.reset_index()


def validate_reproduction(
    raw: pd.DataFrame,
    store_month: pd.DataFrame,
    reg: pd.DataFrame,
    year_indices: pd.DataFrame,
    risk_params: pd.DataFrame,
    model_w: pd.DataFrame,
) -> pd.DataFrame:
    """Audit key quantities reported in the final paper."""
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

    main_rows = raw.loc[raw["업종구분"].isin(MAIN_INDUSTRIES) & raw["year"].between(2018, 2022)]
    positive_activity = store_month.loc[(store_month["sales"] > 0) & (store_month["transactions"] > 0)]
    add("Raw observations", len(raw), 148305, 0)
    add("Main-industry observations", len(main_rows), 93361, 0)
    add("Store-month observations", len(store_month), 5012, 0)
    add("Positive-activity store-months", len(positive_activity), 4990, 0)
    add("Regression sample", len(reg), 3426, 0)
    add("Stores in regression sample", reg["store_id"].nunique(), 113, 0)

    expected_year = {
        ("면세점업", 2020): (-2.889, 0.747, 0.056),
        ("식음료업", 2020): (-0.642, 0.127, 0.526),
        ("판매업", 2022): (0.011, 0.130, 1.011),
    }
    for key, (b, se, idx) in expected_year.items():
        r = year_indices.loc[(year_indices["industry"] == key[0]) & (year_indices["year"] == key[1])].iloc[0]
        add(f"{key} sales coefficient", r["coef_sales"], b, 5e-4)
        add(f"{key} sales clustered SE", r["se_sales"], se, 5e-4)
        add(f"{key} sales index", r["idx_sales"], idx, 5e-4)

    expected_risk = {
        "면세점업": (0.034, 0.008, 52894.494, 336.544, 75.854),
        "식음료업": (0.650, 0.039, 1.032, 1.032, 1.032),
        "판매업": (0.826, 0.064, 0.791, 0.791, 0.791),
    }
    for industry, expected in expected_risk.items():
        r = risk_params.loc[risk_params["industry"] == industry].iloc[0]
        for col, value in zip(
            ["mu_s_hdfe", "var_s_hdfe", "zeta_hdfe", "zeta_0p05", "zeta_0p10"], expected
        ):
            add(f"{industry} {col}", r[col], value, 5e-4)

    expected_w = {
        ("면세점업", "Balanced weights"): 0.987,
        ("면세점업", "Tenant-protection weight"): 0.994,
        ("면세점업", "Airport-revenue priority"): 0.987,
        ("면세점업", "High composite effort-cost scenario"): 0.981,
        ("식음료업", "Balanced weights"): 0.637,
        ("판매업", "Balanced weights"): 0.722,
    }
    for key, expected in expected_w.items():
        r = model_w.loc[(model_w["industry"] == key[0]) & (model_w["scenario"] == key[1])].iloc[0]
        add(f"{key} w_star", r["w_star_clipped"], expected, 5e-4)

    return pd.DataFrame(checks)


def write_outputs(
    outdir: Path,
    raw: pd.DataFrame,
    store_month: pd.DataFrame,
    reg: pd.DataFrame,
    year_indices: pd.DataFrame,
    monthly_indices: pd.DataFrame,
    risk_params: pd.DataFrame,
    tail_robust: pd.DataFrame,
    rent_baseline: pd.DataFrame,
    rent_baseline_store: pd.DataFrame,
    policy_constraints: pd.DataFrame,
    model_w: pd.DataFrame,
) -> None:
    processed = outdir / "processed"
    outputs = outdir / "outputs"
    processed.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    store_month.to_csv(processed / "store_month_panel.csv", index=False, encoding="utf-8-sig")
    reg.to_csv(processed / "regression_sample.csv", index=False, encoding="utf-8-sig")
    rent_baseline_store.to_csv(processed / "normal_period_store_rent_baseline.csv", index=False, encoding="utf-8-sig")

    sample_summary = make_sample_summary(raw, store_month, reg)
    table3_paper = _paper_table3(risk_params)
    table6_paper = _paper_table6(model_w)
    reproduction_checks = validate_reproduction(raw, store_month, reg, year_indices, risk_params, model_w)

    sample_summary.to_csv(outputs / "table1_sample_summary.csv", index=False, encoding="utf-8-sig")
    year_indices.to_csv(outputs / "table2_hdfe_year_indices.csv", index=False, encoding="utf-8-sig")
    monthly_indices.to_csv(outputs / "monthly_hdfe_stress_indices.csv", index=False, encoding="utf-8-sig")
    table3_paper.to_csv(outputs / "table3_contract_risk_parameters.csv", index=False, encoding="utf-8-sig")
    risk_params.to_csv(outputs / "table3_contract_risk_parameters_full_audit.csv", index=False, encoding="utf-8-sig")
    tail_robust.to_csv(outputs / "table3a_tail_robust_burden_risk.csv", index=False, encoding="utf-8-sig")

    dutyfree_note = pd.DataFrame(
        [
            {
                "specification": "Full set",
                "included_categories": "Duty-free, food and beverage, retail",
                "main_implication": "Shows ordinary category variation together with the near-zero duty-free path in this sample.",
            },
            {
                "specification": "Non-DF pooled",
                "included_categories": "F&B and retail",
                "main_implication": "Bounded exposure remains moderate; ordinary hybrid ranges can be evaluated under the stated constraints.",
            },
            {
                "specification": "Duty-free only",
                "included_categories": "Duty-free",
                "main_implication": "Within this sample and stress window, fixed and MAG-like floors are fragile; contingent adjustment merits consideration.",
            },
        ]
    )
    dutyfree_note.to_csv(outputs / "table3b_dutyfree_treatment.csv", index=False, encoding="utf-8-sig")
    rent_baseline.to_csv(outputs / "table4_normal_period_rent_burden.csv", index=False, encoding="utf-8-sig")
    policy_constraints.to_csv(outputs / "table5_policy_constraints.csv", index=False, encoding="utf-8-sig")
    table6_paper.to_csv(outputs / "table6_model_implied_revenue_linked_share.csv", index=False, encoding="utf-8-sig")
    model_w.to_csv(outputs / "table6_model_implied_revenue_linked_share_full_audit.csv", index=False, encoding="utf-8-sig")
    reproduction_checks.to_csv(outputs / "reproduction_checks.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(outputs / "airport_concession_analysis_tables.xlsx", engine="xlsxwriter") as writer:
        sample_summary.to_excel(writer, sheet_name="Table1_Summary", index=False)
        year_indices.to_excel(writer, sheet_name="Table2_YearIndices", index=False)
        table3_paper.to_excel(writer, sheet_name="Table3_RiskParams", index=False)
        risk_params.to_excel(writer, sheet_name="Table3_FullAudit", index=False)
        tail_robust.to_excel(writer, sheet_name="Table3a_TailRobust", index=False)
        dutyfree_note.to_excel(writer, sheet_name="Table3b_DutyFree", index=False)
        rent_baseline.to_excel(writer, sheet_name="Table4_RentBurden", index=False)
        policy_constraints.to_excel(writer, sheet_name="Table5_Policy", index=False)
        table6_paper.to_excel(writer, sheet_name="Table6_ModelW", index=False)
        model_w.to_excel(writer, sheet_name="Table6_FullAudit", index=False)
        monthly_indices.to_excel(writer, sheet_name="Monthly_HDFE", index=False)
        reproduction_checks.to_excel(writer, sheet_name="Checks", index=False)

def run_analysis(raw_path: Path, outdir: Path) -> None:
    raw = read_raw_data(raw_path)
    store_month = construct_store_month(raw)
    reg = construct_regression_sample(store_month)
    year_indices = estimate_shock_indices(reg, shock_type="year")
    monthly_indices = estimate_shock_indices(reg, shock_type="month")
    risk_params = compute_contract_risk_parameters(monthly_indices)
    tail_robust = compute_tail_robust_burden_risk(monthly_indices)
    rent_baseline, rent_baseline_store = compute_rent_baseline(store_month)
    policy_constraints = compute_policy_constraints(year_indices, burden_cap=1.5, revenue_floor=0.8)
    model_w = compute_model_implied_w(risk_params)
    write_outputs(
        outdir,
        raw,
        store_month,
        reg,
        year_indices,
        monthly_indices,
        risk_params,
        tail_robust,
        rent_baseline,
        rent_baseline_store,
        policy_constraints,
        model_w,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce airport retail concession rent-design analysis.")
    parser.add_argument("--raw", type=Path, default=Path("상업시설.xlsx"), help="Path to raw workbook.")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("airport_concession_analysis_reproduction"),
        help="Directory for processed data and output tables.",
    )
    args = parser.parse_args()
    run_analysis(args.raw, args.outdir)
    print(f"Done. Outputs written to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
