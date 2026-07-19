# Airport Concession Rent Design: Revenue Decomposition and Contract Simulation

Reproduction repository for a study of airport retail concession revenue and
rent-contract design. Store-level point-of-sale data from three Korean
airports are decomposed into transaction volume and average spending, fed
through a high-dimensional fixed-effects (HDFE) panel model, and passed
through a five-way contract simulation (fixed, revenue-share, hybrid, MAG,
and passenger-linked rent) to evaluate which rent structures remain feasible
for each concession category under a severe demand shock.

This repository contains the analysis code, a de-identified version of the
underlying panel, the full set of output tables, the manuscript's figures,
and a `docs/` folder documenting how the panel was built before
de-identification. It is intended to let reviewers and readers re-run the
empirical pipeline end to end and verify that every reported number
reproduces exactly from the shared data.

## Repository structure

```
.
├── data/
│   └── store_month_panel_deidentified.csv   # de-identified store-month panel (see below)
├── src/
│   ├── deidentify_data.py     # de-identification step (run once, offline, on the original extract)
│   ├── analysis_core.py       # HDFE estimation, clustered SEs, contract simulation
│   └── run_analysis.py        # entry point: reproduces every table from the de-identified panel
├── outputs/
│   └── tables/                 # generated CSV tables (Table 1-6 + reproduction checks)
├── figures/                    # manuscript figures (see "Figures" below)
├── docs/
│   ├── README.md                                   # what the reference file below is and isn't
│   └── full_pipeline_reference_raw_to_regression.py # raw-to-regression provenance reference (not runnable here; raw data not included)
├── requirements.txt
├── LICENSE
└── README.md
```

## Data and de-identification

The original extract contains commercially sensitive information: real
airport names, operating-company names, individual store/brand names, and
internal customer and contract numbers. **None of that identifying text is
included in this repository.**

Before anything was committed, the original extract was passed once through
[`src/deidentify_data.py`](src/deidentify_data.py), which:

| Field | Treatment |
|---|---|
| Airport name | Replaced with `Airport_A` / `Airport_B` / `Airport_C`, assigned by store-month volume rank rather than by name, so the label cannot be reverse-mapped from public airport traffic rankings |
| Operator (business) name | Replaced with a collision-free anonymized code (`Operator_####`) |
| Store / brand name | Replaced with a collision-free anonymized code (`Store_####`) |
| Internal customer number | Replaced with a collision-free anonymized code (`Customer_####`) |
| Internal contract number | Replaced with a collision-free anonymized code (`Contract_####`) |
| Composite store identifier | Replaced with a single opaque code derived from a salted hash of the full original key, so it carries **no fragment** of the original identifying text |

The salt used for hashing is a local environment variable (`DEID_SALT`) that
is never written to disk or committed. The mapping is therefore
non-reversible from the published data alone.

**What is preserved**, because it is needed to reproduce every reported
statistic and carries no identifying information once the fields above are
removed: industry category, floor, domestic/international designation,
landside/airside designation, bid type, floor area, annual rent, monthly
sales, monthly transaction count, and all date fields.

`data/store_month_panel_deidentified.csv` is the store-month panel (5,012
rows, 248 anonymized stores across three anonymized airports, 2018-2022).
The raw POS-week extract (148,305 rows at weekly granularity, the level at
which the original identifying fields live) is **not** distributed in this
repository; the store-month panel already contains everything needed to
reproduce every table and figure below.

Anonymization was verified to be lossless for reproduction purposes: the
regression sample size, store count, HDFE coefficients, stress-path
statistics, and every scenario-based contract share reproduce **exactly**
against the values reported in the manuscript (see
[`outputs/tables/reproduction_checks.csv`](outputs/tables/reproduction_checks.csv) —
32 / 32 checks pass to within floating-point rounding).

### Provenance reference (`docs/`)

[`docs/full_pipeline_reference_raw_to_regression.py`](docs/full_pipeline_reference_raw_to_regression.py)
is the original, unmodified script that goes all the way from the raw
POS-week extract to the store-month panel and regression sample. It is kept
**only as a provenance reference**, so anyone auditing the pipeline can see
exactly how `data/store_month_panel_deidentified.csv` was built before
de-identification. It is not meant to be run in this repository, since the
raw workbook it expects is not distributed here; see
[`docs/README.md`](docs/README.md) for details. Everything downstream of
store-month aggregation in that reference file — HDFE estimation, clustered
standard errors, the deterministic stress path, and the contract simulation
— is unchanged in [`src/analysis_core.py`](src/analysis_core.py), which is
what actually runs in this repository.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/run_analysis.py \
    --input data/store_month_panel_deidentified.csv \
    --outdir outputs
```

This regenerates every file in `outputs/tables/`, including
`reproduction_checks.csv`, which cross-checks 32 headline numbers (sample
sizes, HDFE coefficients and standard errors, stress-path statistics, and
model-implied contract shares) against the values reported in the
manuscript.

If you are starting from a fresh, non-anonymized extract (e.g., to update the
analysis with a later data pull), run the de-identification step first,
inside a secure/offline environment, before anything touches this
repository:

```bash
export DEID_SALT="choose-a-local-secret-and-do-not-commit-it"
python src/deidentify_data.py --input /path/to/original_extract.csv \
    --output data/store_month_panel_deidentified.csv
```

## Method summary

1. **Revenue decomposition.** Store-month sales are written as transactions
   × average ticket, so `ln(Sales) = ln(Transactions) + ln(Average ticket)`
   holds exactly by construction.
2. **HDFE panel regression.** Store and month-of-year fixed effects are
   absorbed via iterative Frisch-Waugh-Lovell demeaning; standard errors are
   two-way clustered by store and year-month (Cameron, Gelbach & Miller,
   2011), with a small-sample correction that counts the absorbed
   fixed-effect degrees of freedom.
3. **Deterministic stress path.** Industry-month HDFE coefficients are
   exponentiated into a conditional stress-path index — a summary of the
   estimated shock path, not a draw from a sales-state distribution.
4. **Contract simulation.** A normalized contract mix `w ∈ [0,1]` (0 = fully
   fixed rent, 1 = fully revenue-linked) is evaluated against the stress
   path under four policy-weight scenarios, plus a feasible-policy-interval
   test that asks whether an ordinary fixed-variable contract can
   simultaneously cap tenant burden and protect airport revenue.

See the manuscript for the full derivation (contract theory, propositions,
and proofs) and the discussion of what the empirical results imply for
category-specific rent design.

## Figures

**Figure 1. Research framework** — the four-step logic linking revenue
generation (transactions × average spending) to contract theory (fixed,
revenue-share, hybrid, MAG, passenger-linked), empirical estimation, and
policy implications.

![Research framework](figures/figure1_research_framework.png)

**Figure 2. Sample construction** — the reduction from raw POS-week records
to the final regression sample used in every table below.

![Sample construction flow](figures/figure2_sample_construction_flow.png)

**Figure 3. Industry-level revenue recovery paths** — sales, transactions,
and average-ticket indices (2018-2019 baseline = 1.0) by industry, 2020
through May 2022.

![Industry-level revenue recovery paths](figures/figure3_industry_revenue_recovery_paths.png)

**Figure 4. Sensitivity of fixed-rent stress-path exposure** — how the
duty-free exposure index shrinks as the denominator floor ε is tightened,
compared against food-and-beverage, retail, and the pooled non-duty-free
group.

![Sensitivity of fixed-rent stress-path exposure](figures/figure4_fixed_rent_stress_path_sensitivity.png)

**Figure 5. Feasible revenue-linked share intervals** — by industry and
year, under a tenant-burden cap and an airport-revenue floor; duty-free is
infeasible in every year, while food-and-beverage and retail become feasible
during recovery.

![Feasible revenue-linked share intervals](figures/figure5_feasible_revenue_linked_share_intervals.png)

**Figure 6. Scenario-based model-implied revenue-linked shares** — the
optimal normalized contract mix `w*` across four policy-weight scenarios.

![Scenario-based model-implied revenue-linked shares](figures/figure6_scenario_based_revenue_linked_shares.png)

## Output tables

| File | Content |
|---|---|
| `table1_sample_summary.csv` | Raw-to-regression sample construction counts |
| `table2_hdfe_year_indices.csv` | Industry x year HDFE coefficients, clustered SEs, and exponentiated indices for sales, transactions, and average ticket |
| `table3_contract_risk_parameters.csv` | Mean stress-path index, dispersion, and fixed-rent exposure by industry |
| `table3a_tail_robust_burden_risk.csv` | Sensitivity of the fixed-rent exposure index to the denominator floor ε |
| `table4_normal_period_rent_burden.csv` | Normal-period monthly rent-to-sales ratios by industry |
| `table5_policy_constraints.csv` | Feasible revenue-linked share interval under a tenant-burden cap and airport-revenue floor, by industry and year |
| `table6_model_implied_revenue_linked_share.csv` | Scenario-based model-implied revenue-linked share by industry |
| `reproduction_checks.csv` | 32 headline manuscript numbers cross-checked against this run's output |

## Requirements

- Python ≥ 3.10
- `numpy`, `pandas` (see `requirements.txt`)

No proprietary software, statistical packages, or licensed data are
required to reproduce any result in this repository.

## Citation

If you use this code or the de-identified data, please cite the
manuscript (full citation to be added upon publication) and this
repository.

## License

Code: MIT License (see `LICENSE`). The de-identified data are shared for
reproducibility and academic use; please see the "Data and de-identification"
section above for what has been altered relative to the original,
non-public source extract.
