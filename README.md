# Airport Concession Rent Design: Conditional Payment-Feasibility Stress Test

Reproduction repository for a conditional stress test of airport concession payments. Store-level point-of-sale (POS) records from three Korean airports are matched to official airport–route passenger counts, decomposed into passengers, transactions per passenger and average ticket, and passed through closed-form feasibility conditions for fixed, sales-linked and passenger-linked payments under a declared tenant-burden cap and airport-payment floor.

The framework answers one conditional question: **given a declared revenue path and declared payment constraints, which payment formulas and fixed–variable mixes are feasible?** It does not estimate an optimal contract, the causal effect of a contract change, or behavioral responses (prices, effort, investment, passenger behavior). Actual contract terms (guarantee levels, sharing rates, passenger-linked schedules, relief, collections) are not observed.

This repository contains the base analysis code, a de-identified store-month panel, the base output tables, the figure set, and documentation of how the panel was built. Auxiliary inputs and extended scripts used for the passenger-matched and robustness analyses are **available on request** (see [Additional materials](#additional-materials-available-on-request)). The documentation below specifies every analysis precisely enough to reproduce it, and lists [expected headline values](#expected-headline-values) for verification.

## Table of contents

1. [Repository structure](#repository-structure)
2. [Additional materials (available on request)](#additional-materials-available-on-request)
3. [Data and de-identification](#data-and-de-identification)
4. [What changed in this update](#what-changed-in-this-update)
5. [Method specification](#method-specification)
6. [Reproducing the results](#reproducing-the-results)
7. [Expected headline values](#expected-headline-values)
8. [Output tables](#output-tables)
9. [Figures](#figures)
10. [Interpretation and scope](#interpretation-and-scope)
11. [Requirements](#requirements)
12. [Citation](#citation)
13. [License](#license)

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
├── figures/                    # figures (see "Figures" below)
├── docs/
│   ├── README.md                                   # what the reference file below is and isn't
│   └── full_pipeline_reference_raw_to_regression.py # raw-to-regression provenance reference (not runnable here; raw data not included)
├── requirements.txt
├── LICENSE
└── README.md
```

## Additional materials (available on request)

The analyses added in this update rely on inputs and scripts that are not part of the public file tree above. They are provided on reasonable request (for example, by opening an issue in this repository or contacting the maintainer).

| Material | Content |
|---|---|
| Passenger series | Official airport–route–month passenger counts (318 cells = 3 airports × 2 route classes × 53 months), keyed by the same pseudonymous airport labels as the panel |
| Passenger source log | For every cell: source report issue, source-table identifier, URL and the originally printed value; reconciliation and discrepancy checks |
| CPI series | Monthly all-items consumer price index (2020 = 100) with retrieval date and vintage note |
| Data dictionary | Variable definitions, units, category and route-class codes, sample flags |
| Table-to-code index | Table/figure → script → input → output mapping for every extended output |
| Extended scripts | Passenger matching, three-margin decomposition, feasibility conditions, alternative estimands (recorded sums, paired identifiers, balanced panel, PPML), contrasts and inference (Holm, wild bootstrap, simultaneous envelopes), price adjustment, selection and rent-field audits |
| Extended output tables | The tables listed under [Output tables](#output-tables) |

The base pipeline (Step 0 in [Reproducing the results](#reproducing-the-results)) runs from this repository alone.

## Data and de-identification

The original extract contains commercially sensitive information: airport names, operating-company names, individual store/brand names, and internal customer and contract numbers. **None of that identifying text is included in the data files of this repository.** Before anything was committed, the original extract was passed once through [`src/deidentify_data.py`](src/deidentify_data.py):

| Field | Treatment |
|---|---|
| Airport name | Replaced with `Airport_A` / `Airport_B` / `Airport_C`, assigned by store-month volume rank rather than by name |
| Operator (business) name | Replaced with a collision-free anonymized code (`Operator_####`) |
| Store / brand name | Replaced with a collision-free anonymized code (`Store_####`) |
| Internal customer number | Replaced with a collision-free anonymized code (`Customer_####`) |
| Internal contract number | Replaced with a collision-free anonymized code (`Contract_####`) |
| Composite store identifier | Replaced with a single opaque code derived from a salted hash of the full original key |

The salt is a local environment variable (`DEID_SALT`) that is never written to disk or committed, so the identifier mapping is not reversible from the published data alone.

> **Re-identification caveat.** The airport labels are pseudonyms, not a guarantee of anonymity. Combined with externally published descriptive counts (for example, airport-level passenger volumes or record counts), the labels can be linked to real airports. Public official passenger data provided on request are keyed to the same pseudonymous labels. Users should not attempt to re-identify airports, operators or stores. The store-level monetary records are commercially sensitive; they are released for reproducibility and academic use subject to the data provider's permission.

**What is preserved** because it is needed to reproduce every reported statistic: industry category, floor, domestic/international designation, landside/airside designation, bid type, floor area, annual rent, monthly sales, monthly transaction count and all date fields.

`data/store_month_panel_deidentified.csv` is the store-month panel (5,012 rows, 248 anonymized administrative identifiers, three anonymized airports, January 2018–May 2022). The raw POS-week extract (148,305 rows) is **not** distributed.

### Panel field codes

| Field | Values (as stored) | Meaning |
|---|---|---|
| `industry` | `면세점업`, `식음료업`, `판매업` | Duty-free, food and beverage (F&B), retail |
| `domestic_international` | `국내선`, `국제선`, `국내/국제선`, `일반건물`, `화물청사` | Domestic, international, mixed, general building, cargo terminal |
| `landside_airside` | `일반구역`, `보호구역`, `기타` | Landside, airside, other |
| `bid_type` | `경쟁`, `수의` | Competitive, negotiated |

Store identifiers are **administrative identifiers** (airport, customer number, contract number, store name, category, floor, route and zone designations), not verified physical outlets. Contract renewal or name coding can split one operating history into several identifiers.

### Provenance reference (`docs/`)

[`docs/full_pipeline_reference_raw_to_regression.py`](docs/full_pipeline_reference_raw_to_regression.py) is the original, unmodified script that goes from the raw POS-week extract to the store-month panel and regression sample. It is kept only as a provenance reference and cannot be run here because the raw workbook is not distributed. See [`docs/README.md`](docs/README.md).

## What changed in this update

This section lists every change relative to the previous release, with the exact settings needed to reproduce it. Items that depend on the [additional materials](#additional-materials-available-on-request) are marked.

### A. Scope: from scenario simulation to conditional feasibility

| Previous release | This update |
|---|---|
| Five-way contract simulation with a model-implied optimal share `w*` | Closed-form feasibility conditions evaluated on a declared path |
| Policy weights `(λ_A, λ_T)` and an assumed composite effort penalty `Λ_E` | **Removed.** No assumed behavioral parameter enters any reported result |
| Denominator floor ε = 0.10 inside the contract objective | **Removed from all feasibility results.** Maps use unfloored fitted indices; the inverse-index statistic is retained only as a numerical diagnostic |
| Feasibility at one illustrative cap/floor pair | Systematic cap–floor grid (41 × 51 = 2,091 pairs per category and sample) plus monthly, worst-month, settlement-window and passenger-linked tests |
| Passenger-linked payment described but not evaluated | Evaluated with official passenger counts |
| Fixed-effects indices read as percentages of baseline | Reported as *conditional* multiplicative indices; recorded sums and level-mean estimates reported as separate estimands |

The scenario-weighted share calculation (`table6_model_implied_revenue_linked_share.csv`) is still produced by `run_analysis.py` and is still covered by `reproduction_checks.csv`, but it is a **legacy output kept for audit continuity**. It is not used for any reported conclusion.

### B. New input: official passenger series (on request)

- **Source.** Passenger-transport sections of 29 monthly aviation-market-trend reports published by the national aviation portal (Air Portal), covering January 2018–May 2022.
- **Cells.** Current-month and prior-year comparisons provide 318 unique airport × route-class × month cells (3 airports × 2 route classes × 53 months). Each cell retains issue, source-table identifier, URL and printed value in the passenger source log. No missing month is interpolated.
- **Definition.** Fare-paying passengers: domestic = departures; international = departures plus arrivals; the source's domestic-stopover exception is retained. Directional definitions differ across route classes and are **never combined** into a common total.
- **Reconciliation checks (all with zero difference in the selected values).** 30 January–May cumulative values; 24 annual totals; 30 overlapping monthly values reported in more than one issue.
- **One documented discrepancy.** `Airport_A` international traffic in February 2020: 193,121 (contemporaneous report) versus 193,620 (later comparison). The value 193,121 is used because it reconciles with subsequent cumulative totals. Substituting the alternative changes the largest fitted log coefficient by 0.000266.
- **Printed dashes.** 22 dashes are preserved and provisionally encoded as zero reported traffic.
- **Limitation.** Transcription was reconciled against totals but not independently audited cell by cell against source images.

### C. New step: matching POS records to passengers (on request)

- **Key.** Airport × route class × month. Never category alone.
- **Route class.** `국내선` → domestic; `국제선` → international. Records designated mixed (`국내/국제선`), general building (`일반건물`), cargo terminal (`화물청사`) or missing have no unambiguous route class.
- **Sample flow.** Of the 3,426 log-eligible rows, **117** have no unambiguous route match and **24** have zero reported traffic despite positive POS activity. The latter are kept in the matching audit and excluded only from positive-passenger logarithmic analysis; no constant is added to traffic. Result: **3,285 rows, 106 identifiers** (F&B 76, retail 23, duty-free 7).
- **Month assignment.** Weekly POS amounts are assigned to the month containing the week-start date. This can allocate a cross-month week differently from calendar-month passenger counts.
- **Replicated traffic.** The same airport–route–month count attached to different stores is never summed into airport totals.

### D. Extended decomposition

The accounting identity is extended from two to three margins on a common sample:

```
ln S_it = ln P_a(i)r(i)t + ln I_it + ln A_it
```

with `P` official passengers, `I = Q / P` transactions per official passenger and `A = S / Q` average ticket. Coefficients satisfy `β^S = β^P + β^I + β^A` exactly (linear projection on the same design matrix). The passenger-linked burden index is estimated **directly** by fitting `ln P − ln S`, which preserves the covariance of its components; its interval is never obtained by dividing marginal intervals. Transaction intensity is *not* a purchase-conversion probability.

### E. Feasibility conditions (new)

Notation: `x` sales index relative to the 2018–2019 reference, `n` traffic index, `c ≥ 1` tenant-burden cap, `0 ≤ h ≤ 1` airport-payment floor, `w ∈ [0,1]` sales-linked share of the reference payment.

| Test | Condition |
|---|---|
| Fixed–sales-linked mix in month *t* | `c·x_t ≥ h`; feasible set `[max{0,(1−c·x)/(1−x)}, min{1,(1−h)/(1−x)}]` |
| One common mix in every month | `c·x_min ≥ h`; boundary `h_max(c) = min{1, c·x_min}` |
| Settlement over window *H* | `c·x̄_H ≥ h` with `x̄_H` the equal-weight mean over *H* |
| Passenger-linked payment | `h ≤ n_t ≤ c·x_t`; equivalently `n_t ≥ h` and `I_t·A_t ≥ 1/c` |
| Gap when infeasible | `g_t = max{0, h − c·x_t}` per 100 of reference payment |

Normalized payment index `a(w,x) = 1 − w + w·x`; tenant multiplier `b(w,x) = (1−w)/x + w`; `a = x·b`.

- **Policy grid.** 41 caps `c = 1.00, 1.05, …, 3.00` × 51 floors `h = 0.00, 0.02, …, 1.00` = 2,091 pairs per category and sample; two samples × three categories give 12,546 monthly-path combinations. Grid values are illustrative design ranges, not calibrated targets.
- **Window equal-weight mean.** Exact only when reference sales are equal across the months of the window; otherwise approximate (the fitted indices are measured against month-of-year baselines).

### F. Alternative estimands (new; on request)

All are reported as different estimands, not corrections.

| Construction | Definition |
|---|---|
| Recorded sums | Category totals divided by the mean of the same calendar months in 2018 and 2019; composition may change |
| Paired identifiers | Each post-period record compared with the same-identifier, same-calendar-month baseline mean; paired amounts summed on both sides; no zero-filling |
| Balanced panel | Strictly positive in all 53 months: 5 F&B and 2 retail identifiers, 371 observations, no duty-free identifier |
| PPML | Fixed-effects Poisson pseudo-maximum likelihood on nonnegative sales (identifier and month-of-year effects, category-year indicators) |

PPML details: negative net-sales rows are excluded, not recoded; all-zero identifier effects and singleton histories are removed; sales are scaled to KRW millions for numerical conditioning (changes intercepts, not multipliers); full identified dummy design, Newton steps with line search, linear-programming separation check, score-moment and adding-up checks. Sample variants: positive sample (3,426 rows / 113 identifiers); retained identifiers including six zeros (3,432 / 113); all nonnegative records (4,991 rows / 234 identifiers, including eight zeros, after dropping 7 negatives, 7 zero-only identifier records and 7 positive singletons). All specifications converge with relative score error below 2×10⁻¹⁵.

### G. Inference (new; on request)

- **Annual covariance.** Two-way cluster by identifier and year-month: `V_ID + V_YM − V_ID∩YM`, CR1 correction with full-design rank (including absorbed effects), `t` reference with `min(#clusters) − 1 = 52` degrees of freedom. Negative covariance-diagonal estimates are flagged and not converted into p-values or intervals. Intervals are pointwise.
- **Cross-category contrasts.** For each outcome (sales, transactions, ticket) and year (2020, 2021, 2022): `d = β_retail − β_F&B`, `Var(d) = V_RR + V_FF − 2·V_RF`. Reported as index ratio `exp(d)`, pointwise interval, unadjusted p, Holm-adjusted p over the nine primary contrasts within each sample, and Holm over the three ticket contrasts as a sensitivity family.
- **Wild bootstrap.** One-way identifier wild restricted cluster bootstrap, 4,999 Rademacher replications, null imposed in residuals. It does not preserve common year-month dependence and is not a two-way bootstrap.
- **Monthly path uncertainty.** Component-sum covariance `V⁺ = V_ID + V_YM` (weakly larger than the two-way estimator); Bonferroni across the 87 category-month sales coefficients per sample with `t(52, 1 − 0.05/(2·87)) = 3.6685`; limits exponentiated into a simultaneous rectangle. Because feasible sets are monotone in the sales index, the rectangle is propagated to feasible-month counts, inner/outer common-share sets and the all-month floor boundary. These are conservative sensitivity envelopes, not probabilities and not coverage guarantees.

### H. Price adjustment (new; on request)

Sales and average ticket are divided by the monthly all-items CPI (Bank of Korea ECOS series `901Y009`, item `0`, 2020 = 100; retrieved 25 November 2026, Korean time; one consistent vintage including the retrospective 2022 revision documented in the statistical office's 19 December 2023 notice). Transactions, samples and regressors are unchanged. This is a broad purchasing-power adjustment, not a product-price or assortment adjustment. Rent calculations stay in nominal units. Because a common deflator rescales all categories identically, the retail-to-F&B ticket contrast is the same in nominal and real terms.

### I. Selection and measurement audit (new)

- **Mutually exclusive account of all 248 identifiers.** 113 retained, 64 with eligible positive records only in the baseline, 64 only after it, 7 never positive. By category (retained / baseline-only / post-only / never positive): duty-free 7/6/5/0; F&B 82/39/43/4; retail 24/19/16/3.
- **Timing.** All 64 baseline-only identifiers stop recording by December 2019; 50 have a recorded contract expiry before 2020. Omission therefore cannot be read as pandemic closure, and no zero-sales bound is reported (it would mix expiry, renaming and exit).
- **Nonpositive records.** 15 zero-sales and 7 negative-sales monthly records, all with positive transaction counts, are a separate filter.
- **Observable differences.** Standardized differences between retained and baseline-only identifiers (log scale for positive monetary values, area and rent ratio; levels for months recorded), by category.
- **Coverage.** Retained net sales as a share of all net sales recorded in the extract, by category and period (not a market share or population weight).
- **Duty-free sensitivity.** Alternative eligibility rules and leave-one-identifier-out fits.
- **Rent field audit.** The raw field is labeled "annual rental cost"; whether it records fixed rent, a guarantee, a percentage component, an assessed total or collected cash is not established. 421 identifier-month groups contain more than one value (first nonmissing is used); 177 of 248 identifiers have more than one value over their history; the monthly field has zeros and missing values (counts by category in the audit table). Descriptive rent-to-sales medians do not enter the feasibility maps.

### J. Corrections and clarifications to earlier outputs

- The feasibility results never used the denominator floor ε; documentation and outputs now state this explicitly.
- Figures are checked against their tables.
- "Optimal" language was removed from outputs describing scenario-selected shares.
- Annual-index feasibility is retained only as a comparison; monthly and window tests are the primary outputs.

## Method specification

1. **Reference and normalization.** `R^M = R^A/12`; `ρ = R^M/S_0`; `x_it = S_it/S_i0`, where `S_i0` is the mean of the available recorded months in 2018–2019. Requires `R^A > 0` and `S_0 > 0`; zero or missing rent is not assigned an artificial positive reference.
2. **Payment family.** `T_it(w) = (1−w)·R^M + w·ρ·S_it`; passenger-linked `T^PAX = R^M·n_it`.
3. **HDFE regression.** For outcome *k*: `Y_it^k = α_i^k + δ_m(t)^k + Σ_g Σ_y β_gy^k D_igyt + u_it^k`, with identifier and month-of-year effects absorbed by iterative Frisch–Waugh–Lovell demeaning (an equivalent full-dummy design gives identical point estimates and covariances). The 2018–2019 baseline is omitted. Outcomes: log sales, transactions, average ticket and, in the matched sample, log passengers, log transaction intensity and log passenger-linked burden.
4. **Stress path.** Category-year indicators are replaced by category-month indicators (same baseline and fixed effects); `x̂_g,t = exp(β̂_g,t^S)` for the 29 months January 2020–May 2022.
5. **Feasibility maps.** Evaluate the Section E conditions at each fitted month; count feasible months `K(c,h) = Σ_t 1{c·x_t ≥ h}`; compute `x_min`, `x̄_H` and `g`.
6. **Diagnostic only.** Inverse-index statistic `J_g(ε) = mean_t[(1/max{x̂_g,t, ε} − 1)²]` at floors 0, 0.5%, 1%, 2.5%, 5%, 10%, 20%, 30%. It penalizes below-normal burden in high-sales states, is not a distress probability, and does not enter any map.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/run_analysis.py \
    --input data/store_month_panel_deidentified.csv \
    --outdir outputs
```

This regenerates the base tables in `outputs/tables/` (sample flow, HDFE year indices, stress-path summaries, rent ratios, annual feasible intervals, legacy scenario shares) and `reproduction_checks.csv`, which cross-checks 32 headline numbers (32 / 32 pass to within floating-point rounding).

The extended analyses use two additional inputs (the passenger series and the CPI series) and extended scripts, all available on request. Run them in this order; the table-to-code index supplied with the materials lists the script and output file for each step.

| Step | Stage | Inputs | Produces | Availability |
|---|---|---|---|---|
| 0 | Base pipeline (command above) | panel | base tables, 32 checks | This repository |
| 1 | Passenger matching and audit | panel, passenger series | matched sample (3,285 / 106), matching audit | On request |
| 2 | Three-margin decomposition and passenger-linked burden | matched sample | passenger-matched indices, burden by segment | On request |
| 3 | Monthly stress path and feasibility maps | panel (original and matched samples) | feasible-month counts, `x_min`, window sets, gaps, grid | On request |
| 4 | Alternative estimands | panel | recorded sums, paired IDs, balanced panel, PPML | On request |
| 5 | Contrasts and inference | covariance matrices from steps 2–4 | Holm tables, Wald tests, bootstrap p-values, simultaneous envelopes | On request |
| 6 | Price adjustment | panel, CPI series | CPI-adjusted ticket indices | On request |
| 7 | Selection and rent-field audit | panel | inclusion/exclusion, coverage, standardized differences | On request |

Random seeds for bootstrap steps are fixed in the scripts and recorded in the output headers.

Starting from a fresh, non-anonymized extract (for example, a later data pull), run the de-identification step first, inside a secure offline environment, before anything touches this repository:

```bash
export DEID_SALT="choose-a-local-secret-and-do-not-commit-it"
python src/deidentify_data.py --input /path/to/original_extract.csv \
    --output data/store_month_panel_deidentified.csv
```

## Expected headline values

Use these to verify a run. The last column states whether the value can be reproduced from the files in this repository alone.

| Quantity | Expected | Reproducible from this repository |
|---|---|---|
| Raw POS-week records / main-category records | 148,305 / 93,361 | Provenance only (raw data not distributed) |
| Store-months / administrative identifiers | 5,012 / 248 | Yes |
| Log-eligible regression sample | 3,426 rows, 113 identifiers (duty-free 7, F&B 82, retail 24) | Yes |
| Conditional sales index, Jan–May 2022 (log FE, original sample) | duty-free 0.005; F&B 0.779; retail 1.011 | Yes |
| Transactions / ticket index, Jan–May 2022 (original sample) | F&B 0.776 / 1.004; retail 0.901 / 1.122 | Yes |
| Bonferroni critical value `t(52, 1 − 0.05/174)` | 3.6685 | Yes (closed form) |
| Passenger-matched sample | 3,285 rows, 106 identifiers (duty-free 7, F&B 76, retail 23) | On request |
| Passenger-linked burden, all matched | F&B 0.992 [0.762, 1.290]; retail 1.019 [0.795, 1.308] | On request |
| Passenger-linked burden, domestic F&B | 1.235 [1.052, 1.449] (the only one of six segments whose interval excludes 1) | On request |
| Feasible months at c = 1.5, h = 0.8 (matched) | duty-free 0/29; F&B 23/29; retail 25/29 | On request |
| Worst-month index (matched) | duty-free 0.003037; F&B 0.272513 (2020-04); retail 0.200182 (2020-04) | On request |
| Worst-month gap at c = 1.5, h = 0.8 (per 100) | 79.5; 39.1; 50.0 | On request |
| 29-month window mean; feasible set at 1.5 / 0.8 | F&B 0.6753, [0, 0.616]; retail 0.8333, [0, 1] | On request |
| Passenger-linked test, Jan–May 2022 | all-matched F&B misses the floor by 0.013; retail and domestic F&B feasible | On request |
| CPI-adjusted retail ticket index (original / matched) | 1.046 [0.991, 1.105] / 1.041 [0.984, 1.101] | On request |
| Retail-to-F&B ticket ratio, 2022 | 1.117, unadjusted p = 0.015, Holm (nine) 0.138 | On request |
| Simultaneous-envelope feasible months (matched) | F&B 6–28; retail 11–29; duty-free 0–7 | On request |

Small numerical differences in the last digit can arise from floating-point rounding.

## Output tables

Base tables (produced by `run_analysis.py`):

| File | Content |
|---|---|
| `table1_sample_summary.csv` | Raw-to-regression sample construction counts |
| `table2_hdfe_year_indices.csv` | Industry × year HDFE coefficients, clustered SEs and exponentiated indices for sales, transactions and average ticket |
| `table3_contract_risk_parameters.csv` | Mean stress-path index, dispersion and inverse-index diagnostic by industry |
| `table3a_tail_robust_burden_risk.csv` | Sensitivity of the inverse-index diagnostic to the denominator floor ε |
| `table4_normal_period_rent_burden.csv` | Normal-period monthly rent-to-sales ratios by industry |
| `table5_policy_constraints.csv` | Annual-index feasible revenue-linked share interval at the illustrative cap and floor |
| `table6_model_implied_revenue_linked_share.csv` | **Legacy** scenario-weighted share; not used for any reported conclusion |
| `reproduction_checks.csv` | 32 headline numbers cross-checked against this run |

Extended tables (available on request together with the extended scripts):

| Content |
|---|
| Sample flow by category and by airport; annual support and extract-sales coverage |
| Mutually exclusive inclusion/exclusion account and retained-versus-excluded comparison |
| Passenger-matched decomposition and passenger-linked burden by route and zone |
| Feasible-month counts across the cap–floor grid; all-month boundaries and worst-month gaps |
| Month-by-month, all-month and settlement-window feasibility |
| Passenger-linked feasibility and fixed–sales-linked sets |
| Propagated sampling envelopes (counts, common-share sets, floor boundary) |
| Alternative recovery indices (recorded sums, paired identifiers, balanced panel, PPML variants) |
| Retail-versus-F&B contrasts by outcome and year (original and matched samples) |
| CPI-adjusted average-ticket indices |
| Duty-free sensitivity (eligibility rules, leave-one-out) |
| Rent-field audit |

## Figures

The `figures/` folder contains twelve figures. Unless stated otherwise, the feasibility figures use the passenger-matched sample, the stress window January 2020–May 2022 (29 months) and the illustrative targets `c = 1.5`, `h = 0.8` (critical sales index `h/c = 0.533`). These targets are illustrative design values, not recommended policy.

| File | Content |
|---|---|
| `Figure1_framework.png` | **Framework.** Three columns. (A) *Revenue generation*: sales `S = P × I × A` (passengers · transactions per passenger · ticket); store-month fixed-effects decomposition (three airports; log, PPML and recorded-sum estimands); segment paths `x̂(g,t)` and `n(g,t)` by route, zone and category. (B) *Payment accounting*: normalized contract `T(w) = (1−w)R + wρS`; payment index `a = 1 − w + wx` and tenant multiplier `b = a/x`; passenger-linked payment `a = n`, `b = n/x` with traffic as a declared scenario base. (C) *Decision support*: monthly test `cx ≥ h` with count `K(c,h)`; passenger base `h ≤ n ≤ cx`; common mix `c·x_min ≥ h`; settlement window `c·x̄_H ≥ h`; robustness and uncertainty across estimands, samples and bands. The footer states that the sales path is exogenous and behavioral feedback is excluded from the baseline |
| `Figure2_sample_flow.png` | **Sample construction.** 148,305 raw POS-week records → 93,361 main-category records (2018–May 2022) → 5,012 store-months (248 identifiers) → 3,426 regression rows (113 identifiers) → 3,285 passenger-matched rows (106 identifiers). Footer: baseline 2018–2019; stress window January 2020–May 2022 (2022 partial) |
| `Figure3_recovery_paths.png` | **Recovery paths.** Conditional sales (solid), transactions (dashed) and average-ticket (dotted) indices for duty-free, F&B and retail in 2020, 2021 and January–May 2022; 2018–2019 = 1.0 (grey line). Point estimates only, without intervals; panels use different vertical ranges. Duty-free sales and transactions are near zero; F&B sales track transactions; retail sales exceed transactions through a higher ticket |
| `Figure4_passenger_burden.png` | **Passenger-linked burden by segment, January–May 2022.** Fitted passenger index divided by sales index (log scale; reference 1) with pointwise 95% intervals for six segments: all matched (F&B 76, retail 23 identifiers), domestic (49, 17) and domestic airside (12, 4). Only domestic F&B (1.235) excludes 1; domestic airside retail has four identifiers and a very wide interval |
| `Figure5_annual_feasible_intervals.png` | **Annual-index feasible shares.** Feasible interval `[w_L, w_U]` (solid) or conflict `w_L > w_U` (hatched) by category and year at `c = 1.5`, `h = 0.8`. Duty-free is in conflict in every year; F&B 2020 conflicts in the original sample but is feasible in the matched sample, illustrating that annual binary classifications are sensitive to sample composition; F&B 2021–2022 and retail 2020–2022 are feasible |
| `Figure6_FB_map.png` | **F&B cap–floor map.** Colors show the number of feasible fitted months out of 29 (a count, not a probability) over tenant-burden caps `c ∈ [1, 3]` and airport-payment floors `h ∈ [0, 1]`. The blue line is the exact all-month boundary `h = min{1, c·x_min}`: below it a single mix works in every month. The cross marks the illustration `c = 1.5`, `h = 0.8` |
| `Figure7_retail_map.png` | **Retail cap–floor map.** Same construction as F&B. Retail's all-month boundary lies lower than F&B's because its worst month is lower, even though its average recovery is higher |
| `Figure8_frontiers.png` | **All-month feasibility frontiers.** Largest payment floor compatible with every month, as a function of the burden cap, for duty-free, F&B and retail; passenger-matched (solid) and original POS (dashed) paths. These are analytical point-estimate boundaries, not confidence bands. Duty-free is indistinguishable from zero |
| `Figure9_worst_month_window.png` | **Worst month versus settlement window.** (A) Worst-month shortfall `max(0, h − c·x_min)` per 100 of reference payment: duty-free 79.5, F&B 39.1, retail 50.0. (B) For F&B and retail, the worst-month index `x_min` (triangle) and the 29-month window mean `x̄_H` (circle) against the threshold `h/c = 0.533`: the window mean lies above the threshold while the worst month lies far below it |
| `Figure10_passenger_linked_region.png` | **Feasible region for a passenger-linked payment.** Shaded region `h ≤ n ≤ c·x` in the (sales index `x`, traffic index `n`) plane; solid line `n = c·x` (tenant cap), dash-dot line `n = h` (airport floor), dashed line `n = x` (burden 1). January–May 2022 segments: F&B domestic (`b = 1.235`) and retail all matched (`b = 1.019`) are feasible; F&B all matched (`b = 0.992`, open cross) misses the floor by 0.013 |
| `Figure11_envelope.png` | **Sampling sensitivity of the all-month boundary.** For duty-free, F&B and retail: maximum all-month payment floor by burden cap (fitted path, solid line) with the approximate simultaneous sensitivity envelope (shaded; 87-coefficient Bonferroni rectangle with component-sum covariance); dashed line marks the illustrative 80% floor. The envelope is a conservative sensitivity bound, not a future-feasibility probability. Retail's envelope is very wide |
| `FigureD1_dutyfree_map.png` | **Duty-free cap–floor map.** Same construction as Figures 6–7. The fitted path rests on seven retained identifiers (three contributing positive records in 2022), predominantly international; the map is not a description of the whole duty-free category. Almost the entire grid is infeasible; this follows arithmetically from sales about 99.5% below baseline |

Figure data come from the same outputs as the tables; the table-to-code index supplied with the additional materials maps each figure to its generating script and input table.

## Interpretation and scope

- Results are **conditional calculations on a declared path and declared targets**. They show whether targets are compatible, not which contract would have performed better.
- Cap and floor values (for example, 1.5× and 80%) are **illustrative**; no policy threshold is calibrated. The grid shows how conclusions move with them.
- Fixed effects remove time-invariant identifier differences and common seasonality, not all time-varying operating influences. No contract-induced response of effort, pricing, investment or demand is estimated.
- Traffic is an official airport–route measure, not store footfall or the base of any observed lease. Transactions per passenger are not conversion probabilities.
- The panel contains selected administrative histories. Record cessation is not classified as closure. Duty-free is sparse (7 retained identifiers, 3 contributing in 2022) and predominantly international; its near-zero path describes those retained histories only.
- Exponentiated log coefficients are conditional indices, not aggregate arithmetic sales ratios; recorded sums and level-mean estimates answer different questions.
- Envelopes are conservative sensitivity bounds on a fitted historical path, not probabilities of future feasibility, collection or survival.
- The data end in May 2022. Any later payment-formula change cannot be evaluated with these data.

## Requirements

- Python ≥ 3.10
- `numpy`, `pandas` (see `requirements.txt`) for the base pipeline; the extended scripts supplied on request may list further packages

No proprietary software or licensed data are required.

## Citation

If you use this code or the de-identified data, please cite this repository (full citation to be added upon publication).

## License

Code: MIT License (see `LICENSE`). The de-identified data are shared for reproducibility and academic use; see [Data and de-identification](#data-and-de-identification) for what has been altered relative to the original, non-public source extract.
