"""
Data Cleaning & Reporting Automation
--------------------------------------
Ingests a raw, messy dataset, runs a repeatable cleaning pipeline (missing
values, duplicates, inconsistent formats/casing/types), and generates an
automated data-quality report with before/after metrics and charts.

Run locally:
    pip install pandas numpy matplotlib
    python clean_and_report.py

Input:
    messy_orders.csv (bundled sample) — or point INPUT_FILE at your own
    export. The pipeline below is written for an orders-style dataset but
    each step is generic; adapt the column list to your schema.

Output:
    cleaned_orders.csv      — cleaned dataset
    cleaning_report.json    — issue counts, before/after stats, log of actions
    quality_overview.png    — missingness & duplicate summary chart
    distribution_check.png  — before/after distribution for a key numeric field
"""

import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_FILE = "messy_orders.csv"
TEXT_COLUMNS = ["CustomerName", "City", "Product", "Channel"]
DATE_COLUMNS = ["OrderDate"]
CURRENCY_COLUMNS = ["UnitPrice"]
NUMERIC_COLUMNS = ["Age", "Quantity", "Revenue", "UnitPrice"]
DEDUP_SUBSET = None   # None = check full-row duplicates; or set e.g. ["OrderID"]

log = []  # human-readable record of every cleaning action taken
def note(msg):
    print(msg)
    log.append(msg)

# ---------------------------------------------------------------- 1. load
# Read currency columns as strings first — pandas' automatic type inference
# will silently convert values like "$145.03" to NaN if the column is read
# as numeric, destroying data before cleaning ever sees it.
df_raw = pd.read_csv(INPUT_FILE, dtype={c: str for c in CURRENCY_COLUMNS})
note(f"Loaded raw file: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns.")

before = {
    "rows": int(len(df_raw)),
    "duplicate_rows": int(df_raw.duplicated(subset=DEDUP_SUBSET).sum()),
    "missing_by_column": df_raw.isna().sum().to_dict(),
    "missing_total": int(df_raw.isna().sum().sum()),
}

df = df_raw.copy()

# ---------------------------------------------------------------- 2. standardize column names
df.columns = [c.strip() for c in df.columns]

# ---------------------------------------------------------------- 3. text fields: trim, fix casing, normalize
for col in TEXT_COLUMNS:
    if col not in df.columns:
        continue
    n_before = df[col].astype(str).ne(df[col].astype(str).str.strip().str.title()).sum()
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace({"nan": np.nan, "None": np.nan})
    df[col] = df[col].apply(lambda v: v.title() if isinstance(v, str) else v)
    note(f"Standardized text formatting in '{col}' (trimmed whitespace, normalized casing).")

# ---------------------------------------------------------------- 4. currency / numeric cleanup
for col in CURRENCY_COLUMNS:
    if col not in df.columns:
        continue
    cleaned = df[col].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    n_fixed = (cleaned != df[col].astype(str)).sum()
    df[col] = pd.to_numeric(cleaned, errors="coerce")
    note(f"Parsed '{col}' as numeric, stripping currency symbols ({n_fixed} values reformatted).")

for col in NUMERIC_COLUMNS:
    if col not in df.columns:
        continue
    df[col] = pd.to_numeric(df[col], errors="coerce")

# flag and null-out implausible values (e.g. negative age)
if "Age" in df.columns:
    invalid_age = ((df["Age"] < 0) | (df["Age"] > 110))
    n_invalid = int(invalid_age.sum())
    df.loc[invalid_age, "Age"] = np.nan
    note(f"Flagged {n_invalid} implausible 'Age' values (negative or >110) as missing.")

# ---------------------------------------------------------------- 5. date parsing (multiple formats)
for col in DATE_COLUMNS:
    if col not in df.columns:
        continue
    parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
    n_failed = parsed.isna().sum() - df[col].isna().sum()
    df[col] = parsed
    note(f"Parsed '{col}' from mixed date formats ({n_failed} values could not be parsed and are now null).")

# ---------------------------------------------------------------- 6. missing value handling
missing_actions = {}
if "Email" in df.columns:
    n_missing = df["Email"].isna().sum()
    df["Email"] = df["Email"].str.lower() if df["Email"].dtype == object else df["Email"]
    df["EmailMissing"] = df["Email"].isna()
    missing_actions["Email"] = f"Lowercased for consistency; {n_missing} missing values flagged via 'EmailMissing' (not imputed — contact info shouldn't be guessed)."

if "Age" in df.columns:
    median_age = df["Age"].median()
    n_missing = df["Age"].isna().sum()
    df["Age"] = df["Age"].fillna(median_age)
    missing_actions["Age"] = f"{n_missing} missing/invalid values imputed with median age ({median_age:.0f})."

if "Revenue" in df.columns and "UnitPrice" in df.columns and "Quantity" in df.columns:
    n_missing = df["Revenue"].isna().sum()
    recompute = df["UnitPrice"] * df["Quantity"]
    df["Revenue"] = df["Revenue"].fillna(recompute)
    still_missing = df["Revenue"].isna().sum()
    missing_actions["Revenue"] = (f"{n_missing} missing values recomputed as UnitPrice x Quantity "
                                   f"({still_missing} remain null where inputs were also missing).")

for col, msg in missing_actions.items():
    note(f"'{col}': {msg}")

# ---------------------------------------------------------------- 7. deduplication
n_before_dedupe = len(df)
df = df.drop_duplicates(subset=DEDUP_SUBSET, keep="first").reset_index(drop=True)
n_removed = n_before_dedupe - len(df)
note(f"Removed {n_removed} duplicate rows ({'full-row match' if DEDUP_SUBSET is None else f'matched on {DEDUP_SUBSET}'}).")

# ---------------------------------------------------------------- 8. final quality summary
after = {
    "rows": int(len(df)),
    "duplicate_rows": int(df.duplicated(subset=DEDUP_SUBSET).sum()),
    "missing_by_column": df.isna().sum().to_dict(),
    "missing_total": int(df.isna().sum().sum()),
}

completeness_before = round(100 * (1 - before["missing_total"] / (before["rows"] * df_raw.shape[1])), 1)
completeness_after = round(100 * (1 - after["missing_total"] / (after["rows"] * df.shape[1])), 1)

report = {
    "input_file": INPUT_FILE,
    "rows_before": before["rows"],
    "rows_after": after["rows"],
    "duplicates_removed": n_removed,
    "missing_total_before": before["missing_total"],
    "missing_total_after": after["missing_total"],
    "missing_by_column_before": before["missing_by_column"],
    "missing_by_column_after": after["missing_by_column"],
    "completeness_pct_before": completeness_before,
    "completeness_pct_after": completeness_after,
    "actions_log": log,
}

df.to_csv("cleaned_orders.csv", index=False)
with open("cleaning_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

note(f"\nCompleteness: {completeness_before}% -> {completeness_after}%")
note(f"Rows: {before['rows']} -> {after['rows']} ({n_removed} duplicates removed)")
note("Saved: cleaned_orders.csv, cleaning_report.json")

# ---------------------------------------------------------------- 9. charts
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
cols = [c for c in df_raw.columns]
miss_before = [before["missing_by_column"].get(c, 0) for c in cols]
miss_after = [after["missing_by_column"].get(c, 0) for c in cols]
x = np.arange(len(cols))
axes[0].bar(x - 0.2, miss_before, width=0.4, color="#A8412F", label="Before")
axes[0].bar(x + 0.2, miss_after, width=0.4, color="#2E6B52", label="After")
axes[0].set_xticks(x); axes[0].set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
axes[0].set_title("Missing Values by Column"); axes[0].legend(frameon=False)

axes[1].bar(["Before", "After"], [before["duplicate_rows"], after["duplicate_rows"]],
            color=["#A8412F", "#2E6B52"])
axes[1].set_title("Duplicate Rows")
fig.tight_layout()
fig.savefig("quality_overview.png", dpi=150)
plt.close(fig)

if "Revenue" in df.columns:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df_raw["Revenue"].dropna(), bins=30, alpha=0.5, label="Before", color="#A8412F")
    ax.hist(df["Revenue"].dropna(), bins=30, alpha=0.5, label="After", color="#2E6B52")
    ax.set_title("Revenue Distribution — Before vs. After Cleaning")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("distribution_check.png", dpi=150)
    plt.close(fig)

print("Saved: quality_overview.png, distribution_check.png")
