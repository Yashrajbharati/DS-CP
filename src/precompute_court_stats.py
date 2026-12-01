"""
JUSTICE-RX: Precompute Court Statistics
========================================
Scans all parquet splits (train/val/test) row-group by row-group
and produces lightweight aggregated files for the dashboard.

Output files in data/processed/:
  1. court_hierarchy.json   – State→District→Court name lookup
  2. court_stats.parquet    – Per-court aggregate metrics
  3. court_type_stats.parquet – Per (court, case_type) metrics
  4. court_yearly_stats.parquet – Per (court, year) metrics
  5. type_name_lookup.json  – type_name code → readable name
"""

import json, os, sys, csv, math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
KEYS_DIR = PROJECT_ROOT / "data" / "raw" / "csv" / "keys"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Court hierarchy from key CSVs ────────────────────────
def build_hierarchy():
    print("Building court hierarchy from key CSVs...")
    states = {}
    districts = defaultdict(dict)
    courts = defaultdict(lambda: defaultdict(dict))

    with open(KEYS_DIR / "cases_court_key.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sc = row["state_code"].strip()
            dc = row["dist_code"].strip()
            cn = row["court_no"].strip()
            states[sc] = row["state_name"].strip()
            districts[sc][dc] = row.get("district_name", "").strip()
            courts[sc][dc][cn] = row.get("court_name", "").strip()

    hierarchy = {
        "states": dict(sorted(states.items())),
        "districts": {k: dict(sorted(v.items())) for k, v in sorted(districts.items())},
        "courts": {
            sk: {dk: dict(sorted(cv.items())) for dk, cv in sorted(dv.items())}
            for sk, dv in sorted(courts.items())
        },
    }
    out_path = OUT_DIR / "court_hierarchy.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(hierarchy, f, ensure_ascii=False)
    print(f"  → {out_path}  ({len(states)} states, "
          f"{sum(len(v) for v in districts.values())} districts, "
          f"{sum(sum(len(c) for c in d.values()) for d in courts.values())} courts)")
    return hierarchy

# ── 2. Type-name lookup ─────────────────────────────────────
def build_type_lookup():
    print("Building type_name lookup...")
    lookup = {}
    with open(KEYS_DIR / "type_name_key.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tn = row.get("type_name", "")
            ts = row.get("type_name_s", "")
            if tn and ts:
                key = str(float(tn)) if tn.isdigit() else tn
                if key not in lookup:
                    lookup[key] = ts
    out_path = OUT_DIR / "type_name_lookup.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lookup, f, ensure_ascii=False)
    print(f"  → {out_path}  ({len(lookup)} types)")
    return lookup

# ── 3. Streaming aggregation over parquet row groups ────────
COLS_NEEDED = [
    "state_code", "dist_code", "court_no", "type_name", "type_name_s",
    "filing_year", "is_resolved", "is_pending", "is_delayed",
    "duration_months", "court_monthly_filings", "court_pending_load",
    "court_clearance_ratio", "court_total_cases",
    "court_mean_duration", "court_median_duration",
    "cat_median_duration", "cat_mean_duration", "cat_std_duration",
]

def _safe_div(a, b):
    return a / b if b > 0 else 0.0

def aggregate_splits():
    """Stream through all split parquet files, aggregate per-court stats."""
    # Accumulators keyed by (state_code, dist_code, court_no)
    court_acc = defaultdict(lambda: {
        "total": 0, "resolved": 0, "pending": 0, "delayed": 0,
        "dur_sum": 0.0, "dur_count": 0,
        "dur_vals": [],  # keep capped list for approximate median
        "filings_sum": 0, "filings_n": 0,
        "cr_sum": 0.0, "cr_n": 0,
        "pl_sum": 0.0, "pl_n": 0,
        "tc_max": 0,
        "cm_dur_sum": 0.0, "cm_dur_n": 0,
        "cmd_dur_sum": 0.0, "cmd_dur_n": 0,
    })
    # Per (court, type)
    ct_acc = defaultdict(lambda: {
        "total": 0, "resolved": 0, "pending": 0, "delayed": 0,
        "dur_sum": 0.0, "dur_count": 0,
        "type_name_s": "",
        "years": set(),
    })
    # Per (court, year)
    cy_acc = defaultdict(lambda: {
        "filings": 0, "resolved": 0, "pending": 0,
        "dur_sum": 0.0, "dur_count": 0,
    })

    split_files = sorted(SPLITS_DIR.glob("*.parquet"))
    print(f"Aggregating from {len(split_files)} split file(s)...")

    for fpath in split_files:
        pf = pq.ParquetFile(fpath)
        n_rg = pf.metadata.num_row_groups
        print(f"  {fpath.name}: {pf.metadata.num_rows:,} rows, {n_rg} row groups")

        for rg_idx in range(n_rg):
            # Read only needed columns
            available = [c for c in COLS_NEEDED if c in [f.name for f in pf.schema_arrow]]
            tbl = pf.read_row_group(rg_idx, columns=available)
            df = tbl.to_pandas()

            # Ensure int keys
            for col in ["state_code", "dist_code", "court_no"]:
                df[col] = df[col].astype(int)

            # Court-level accumulation
            for (sc, dc, cn), g in df.groupby(["state_code", "dist_code", "court_no"]):
                key = (int(sc), int(dc), int(cn))
                acc = court_acc[key]
                acc["total"] += len(g)
                acc["resolved"] += int(g["is_resolved"].sum())
                acc["pending"] += int(g["is_pending"].sum())
                if "is_delayed" in g.columns:
                    acc["delayed"] += int(g["is_delayed"].fillna(0).sum())
                dur = g.loc[g["is_resolved"] == True, "duration_months"].dropna()
                if len(dur) > 0:
                    acc["dur_sum"] += dur.sum()
                    acc["dur_count"] += len(dur)
                    # Sample some for approximate median
                    if len(acc["dur_vals"]) < 2000:
                        acc["dur_vals"].extend(dur.sample(min(100, len(dur)), random_state=42).tolist())
                if "court_monthly_filings" in g.columns:
                    vals = g["court_monthly_filings"].dropna()
                    if len(vals) > 0:
                        acc["filings_sum"] += vals.iloc[0]
                        acc["filings_n"] += 1
                if "court_clearance_ratio" in g.columns:
                    vals = g["court_clearance_ratio"].dropna()
                    if len(vals) > 0:
                        acc["cr_sum"] += vals.mean()
                        acc["cr_n"] += 1
                if "court_pending_load" in g.columns:
                    vals = g["court_pending_load"].dropna()
                    if len(vals) > 0:
                        acc["pl_sum"] += vals.mean()
                        acc["pl_n"] += 1
                if "court_total_cases" in g.columns:
                    vals = g["court_total_cases"].dropna()
                    if len(vals) > 0:
                        acc["tc_max"] = max(acc["tc_max"], int(vals.max()))
                if "court_mean_duration" in g.columns:
                    vals = g["court_mean_duration"].dropna()
                    if len(vals) > 0:
                        acc["cm_dur_sum"] += vals.mean()
                        acc["cm_dur_n"] += 1
                if "court_median_duration" in g.columns:
                    vals = g["court_median_duration"].dropna()
                    if len(vals) > 0:
                        acc["cmd_dur_sum"] += vals.mean()
                        acc["cmd_dur_n"] += 1

            # Court-type accumulation
            type_col = "type_name"
            type_s_col = "type_name_s"
            for (sc, dc, cn, tn), g in df.groupby(["state_code", "dist_code", "court_no", type_col]):
                key = (int(sc), int(dc), int(cn), float(tn) if not pd.isna(tn) else -1)
                acc = ct_acc[key]
                acc["total"] += len(g)
                acc["resolved"] += int(g["is_resolved"].sum())
                acc["pending"] += int(g["is_pending"].sum())
                if "is_delayed" in g.columns:
                    acc["delayed"] += int(g["is_delayed"].fillna(0).sum())
                dur = g.loc[g["is_resolved"] == True, "duration_months"].dropna()
                if len(dur) > 0:
                    acc["dur_sum"] += dur.sum()
                    acc["dur_count"] += len(dur)
                if type_s_col in g.columns and not acc["type_name_s"]:
                    vals = g[type_s_col].dropna()
                    if len(vals) > 0:
                        acc["type_name_s"] = str(vals.iloc[0])
                if "filing_year" in g.columns:
                    acc["years"].update(g["filing_year"].dropna().unique().tolist())

            # Court-year accumulation
            if "filing_year" in df.columns:
                for (sc, dc, cn, fy), g in df.groupby(["state_code", "dist_code", "court_no", "filing_year"]):
                    key = (int(sc), int(dc), int(cn), int(fy))
                    acc = cy_acc[key]
                    acc["filings"] += len(g)
                    acc["resolved"] += int(g["is_resolved"].sum())
                    acc["pending"] += int(g["is_pending"].sum())
                    dur = g.loc[g["is_resolved"] == True, "duration_months"].dropna()
                    if len(dur) > 0:
                        acc["dur_sum"] += dur.sum()
                        acc["dur_count"] += len(dur)

            if (rg_idx + 1) % 10 == 0:
                print(f"    ... processed {rg_idx + 1}/{n_rg} row groups")

    return court_acc, ct_acc, cy_acc


def save_court_stats(court_acc):
    print("Saving court_stats.parquet...")
    rows = []
    for (sc, dc, cn), acc in court_acc.items():
        avg_dur = _safe_div(acc["dur_sum"], acc["dur_count"])
        med_dur = float(np.median(acc["dur_vals"])) if acc["dur_vals"] else avg_dur
        rows.append({
            "state_code": sc, "dist_code": dc, "court_no": cn,
            "total_cases": acc["total"],
            "resolved_count": acc["resolved"],
            "pending_count": acc["pending"],
            "delayed_count": acc["delayed"],
            "delay_rate": _safe_div(acc["delayed"], acc["resolved"]),
            "avg_duration_months": round(avg_dur, 2),
            "median_duration_months": round(med_dur, 2),
            "avg_monthly_filings": round(_safe_div(acc["filings_sum"], max(acc["filings_n"], 1)), 1),
            "clearance_ratio": round(_safe_div(acc["cr_sum"], max(acc["cr_n"], 1)), 4),
            "pending_load": round(_safe_div(acc["pl_sum"], max(acc["pl_n"], 1)), 2),
            "court_mean_duration": round(_safe_div(acc["cm_dur_sum"], max(acc["cm_dur_n"], 1)), 2),
            "court_median_duration": round(_safe_div(acc["cmd_dur_sum"], max(acc["cmd_dur_n"], 1)), 2),
        })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "court_stats.parquet"
    df.to_parquet(path, index=False)
    print(f"  → {path}  ({len(df)} courts)")
    return df


def save_court_type_stats(ct_acc):
    print("Saving court_type_stats.parquet...")
    rows = []
    for (sc, dc, cn, tn), acc in ct_acc.items():
        n_years = max(len(acc["years"]), 1)
        avg_monthly_disp = acc["resolved"] / (n_years * 12)
        months_to_clear = _safe_div(acc["pending"], max(avg_monthly_disp, 0.01))
        rows.append({
            "state_code": sc, "dist_code": dc, "court_no": cn,
            "type_name": tn, "type_name_s": acc["type_name_s"],
            "total_cases": acc["total"],
            "resolved_count": acc["resolved"],
            "pending_count": acc["pending"],
            "delayed_count": acc["delayed"],
            "delay_rate": _safe_div(acc["delayed"], max(acc["resolved"], 1)),
            "avg_duration_months": round(_safe_div(acc["dur_sum"], max(acc["dur_count"], 1)), 2),
            "median_duration_months": round(_safe_div(acc["dur_sum"], max(acc["dur_count"], 1)), 2),
            "avg_monthly_disposals": round(avg_monthly_disp, 2),
            "months_to_clear": round(months_to_clear, 1),
        })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "court_type_stats.parquet"
    df.to_parquet(path, index=False)
    print(f"  → {path}  ({len(df)} rows)")
    return df


def save_court_yearly_stats(cy_acc):
    print("Saving court_yearly_stats.parquet...")
    rows = []
    for (sc, dc, cn, fy), acc in cy_acc.items():
        rows.append({
            "state_code": sc, "dist_code": dc, "court_no": cn,
            "filing_year": fy,
            "filings_count": acc["filings"],
            "resolved_count": acc["resolved"],
            "pending_count": acc["pending"],
            "clearance_ratio": round(_safe_div(acc["resolved"], max(acc["filings"], 1)), 4),
            "avg_duration_months": round(_safe_div(acc["dur_sum"], max(acc["dur_count"], 1)), 2),
        })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "court_yearly_stats.parquet"
    df.to_parquet(path, index=False)
    print(f"  → {path}  ({len(df)} rows)")
    return df


# ── Main ────────────────────────────────────────────────────
def save_pune_evidence():
    """Compute the exact historical comparison separately from the trained model inputs."""
    filters = [("state_code", "=", 1), ("dist_code", "=", 25),
               ("court_no", "in", [1, 2]), ("is_resolved", "=", True)]
    cols = ["court_no", "type_name", "duration_months", "is_delayed"]
    cases = pd.concat([pd.read_parquet(SPLITS_DIR / f"{split}.parquet", columns=cols, filters=filters)
                       for split in ("train", "val", "test")]).dropna(subset=["duration_months", "is_delayed"])
    result = cases.groupby(["court_no", "type_name"]).agg(
        resolved=("duration_months", "count"), median_months=("duration_months", "median"),
        delayed=("is_delayed", "sum"))
    result.to_csv(OUT_DIR.parent / "pune_historical_evidence.csv")


if __name__ == "__main__":
    build_hierarchy()
    build_type_lookup()
    court_acc, ct_acc, cy_acc = aggregate_splits()
    cs = save_court_stats(court_acc)
    cts = save_court_type_stats(ct_acc)
    cys = save_court_yearly_stats(cy_acc)
    save_pune_evidence()
    print("\n=== SUMMARY ===")
    print(f"Courts:      {len(cs)}")
    print(f"Court×Type:  {len(cts)}")
    print(f"Court×Year:  {len(cys)}")
    print(f"Avg delay rate: {cs['delay_rate'].mean():.3f}")
    print(f"Avg duration:   {cs['avg_duration_months'].mean():.1f} months")
    print("Done!")
