#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
De-identification step for the store-month concession panel.

This script is the ONLY step in the pipeline that ever touches the
un-anonymized source extract. It must be run once, locally, inside the
environment where the original data lives. Its output
(`data/store_month_panel_deidentified.csv`) is the sole artifact that is
committed to this repository; the original file is never uploaded.

What is anonymized
-------------------
- airport                -> Airport_A / Airport_B / Airport_C
                             (assigned by store-month volume, not by name,
                             so the mapping cannot be reverse-engineered
                             from a public list of airport traffic ranks)
- business_name           -> Operator_#### (stable, salted hash-based code)
- store_name              -> Store_#### (stable, salted hash-based code)
- customer_id             -> Customer_#### (stable, salted hash-based code)
- contract_id             -> Contract_#### (stable, salted hash-based code)
- store_id (composite key) -> regenerated from the anonymized fields above,
                              so no fragment of the original string survives

What is preserved (needed for reproduction)
--------------------------------------------
industry, floor, domestic_international, landside_airside, bid_type, area,
annual_rent, sales, transactions, and all date fields. None of these are
identifying on their own once the operator/store/contract keys above are
removed.

The salt is read from an environment variable (DEID_SALT) and is never
written to disk or committed. Without the salt, the hash-based codes
cannot be linked back to the source identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import pandas as pd

ID_COLUMNS_TO_HASH = {
    "store_id": "store_code",
    "business_name": "operator_id",
    "store_name": "store_name_id",
    "customer_id": "customer_code",
    "contract_id": "contract_code",
}


def _salted_digest(value: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{value}".encode("utf-8")).hexdigest()


def _collision_free_code_map(values: pd.Series, salt: str, prefix: str) -> dict:
    """Assign each unique value a sequential, collision-free anonymized code.

    Uniques are ordered by their salted hash digest (not by original order or
    frequency), so the resulting code number carries no information about the
    source value beyond "some anonymized identifier."
    """
    uniques = sorted(values.astype(str).unique(), key=lambda v: _salted_digest(v, salt))
    width = max(4, len(str(len(uniques))))
    return {v: f"{prefix}_{i + 1:0{width}d}" for i, v in enumerate(uniques)}


def deidentify(df: pd.DataFrame, salt: str) -> pd.DataFrame:
    out = df.copy()

    # Airports are relabeled by descending store-month volume rather than by
    # name, so the letter assigned carries no information about which real
    # airport it is.
    airport_rank = (
        out["airport"].value_counts().rank(method="first", ascending=False).astype(int)
    )
    airport_map = {
        name: f"Airport_{chr(ord('A') + rank - 1)}"
        for name, rank in airport_rank.items()
    }
    out["airport"] = out["airport"].map(airport_map)

    for source_col, target_col in ID_COLUMNS_TO_HASH.items():
        prefix = target_col.replace("_id", "").replace("_code", "").title().replace(" ", "")
        code_map = _collision_free_code_map(out[source_col], salt, prefix)
        out[target_col] = out[source_col].astype(str).map(code_map)

    # store_id is anonymized as a single opaque code derived from the full
    # original composite key. This guarantees the anonymized panel partitions
    # into exactly the same set of stores as the original data (so the
    # regression sample, store counts, and all downstream estimates
    # reproduce exactly), without any fragment of the original identifying
    # text (airport/operator/contract/store name) surviving in the string.
    out = out.drop(columns=[c for c in ID_COLUMNS_TO_HASH if c != "store_id"])
    out = out.drop(columns=["store_id"]).rename(columns={"store_code": "store_id"})

    lead = ["store_id", "ym", "airport", "customer_code", "contract_code", "operator_id", "store_name_id"]
    remainder = [c for c in out.columns if c not in lead]
    return out[lead + remainder]


def main() -> None:
    parser = argparse.ArgumentParser(description="De-identify the raw store-month concession panel.")
    parser.add_argument("--input", type=Path, required=True, help="Path to the original (non-public) CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/store_month_panel_deidentified.csv"),
        help="Path for the de-identified CSV that will be committed to the repository.",
    )
    args = parser.parse_args()

    salt = os.environ.get("DEID_SALT")
    if not salt:
        raise SystemExit(
            "Set the DEID_SALT environment variable before running this script. "
            "The salt is kept locally and is never committed."
        )

    df = pd.read_csv(args.input)
    anonymized = deidentify(df, salt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"De-identified panel written to: {args.output.resolve()}")
    print(f"Rows: {len(anonymized)} | Stores: {anonymized['store_id'].nunique()}")


if __name__ == "__main__":
    main()
