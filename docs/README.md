# docs/

`full_pipeline_reference_raw_to_regression.py` is the original, unmodified
analysis script used internally to go from the raw POS-week extract
(148,305 rows, real airport/operator/store names, internal customer and
contract numbers) all the way to the store-month panel and regression
sample.

It is kept here **only as a provenance reference** — to show exactly how
the store-month panel in `data/store_month_panel_deidentified.csv` was
constructed before de-identification. It is not meant to be run directly,
since it expects the raw, non-public workbook as input and that workbook is
not part of this repository.

The functions in `src/analysis_core.py` that run everything from
`construct_regression_sample` onward (the HDFE estimation, clustered
standard errors, deterministic stress-path construction, and contract
simulation) are unchanged from this reference file.
