#!/usr/bin/env python3
"""Step 03: download candidate sources for the post-consultation texts and
report their coverage.

  A. glossAPI/hellenic-parliament-legislative-work (gated; bills as submitted
     to Parliament, 2020-10 to 2026-04, with impact assessments).
  B. syn-nomos/Greek_Legal_Reference_Texts, metadata index only (laws from ET.gr).

Outputs:
  data/raw/parliament/...           parquet file(s)
  data/raw/fek/nomos/dataset_metadata.csv
  logs/legislation_summary.txt      (upload this)
"""
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PARL_DIR = ROOT / "data/raw/parliament"
NOMOS_DIR = ROOT / "data/raw/fek/nomos"
LOG = ROOT / "logs/legislation_summary.txt"
PARL = "glossAPI/hellenic-parliament-legislative-work"
NOMOS = "syn-nomos/Greek_Legal_Reference_Texts"


def parliament(log):
    files = HfApi().list_repo_files(PARL, repo_type="dataset")
    log.write(f"[A] {PARL} files: {files}\n")
    pqs = [Path(hf_hub_download(PARL, f, repo_type="dataset", local_dir=PARL_DIR))
           for f in files if f.endswith(".parquet")]
    df = pd.concat([pd.read_parquet(p) for p in pqs], ignore_index=True)
    log.write(f"rows {len(df)}\ncolumns {list(df.columns)}\n")
    for c in df.columns:
        if "ημερομην" in c.lower():
            log.write(f"{c}: {df[c].min()} .. {df[c].max()}\n")
    for c in ("Τύπος", "Υπουργείο"):
        if c in df.columns:
            log.write(f"\n{c} counts:\n{df[c].value_counts().head(30).to_string()}\n")
    if "Φάση_επεξεργασίας" in df.columns:
        log.write(f"\nΦάση_επεξεργασίας sample:\n{df['Φάση_επεξεργασίας'].dropna().head(10).to_string()}\n")
    if "md_text" in df.columns:
        lens = df["md_text"].fillna("").str.len()
        log.write(f"\nmd_text length: median {int(lens.median())}, max {int(lens.max())}\n")
        edu = df[df.get("Υπουργείο", pd.Series("", index=df.index)).fillna("").str.contains("Παιδε")]
        if len(edu):
            r = edu.iloc[0]
            log.write(f"\nEXAMPLE education record: {r.get('Τίτλος')}\n")
            for c in ("Σύνδεσμος_νομοσχεδίου", "Διατάξεις_Σχεδίου_ή_Πρότασης_Νόμου",
                      "Ανάλυση_Συνεπειών_Ρύθμισης", "Φάση_επεξεργασίας"):
                log.write(f"  {c}: {str(r.get(c))[:300]}\n")
            txt = str(r["md_text"])
            log.write(f"  md_text head:\n{txt[:1500]}\n  ...\n  md_text tail:\n{txt[-800:]}\n")


def nomos(log):
    p = Path(hf_hub_download(NOMOS, "dataset_metadata.csv", repo_type="dataset", local_dir=NOMOS_DIR))
    m = pd.read_csv(p)
    log.write(f"\n[B] {NOMOS} metadata rows {len(m)}\ncolumns {list(m.columns)}\n")
    ft = m["full_title"].fillna("").astype(str)
    is_law = ft.str.upper().str.contains(r"ΝΟΜΟΣ")
    year = ft.str.extract(r"\d{3,4}\s*/\s*((?:19|20)\d{2})")[0]
    log.write(f"laws (ΝΟΜΟΣ in full_title): {int(is_law.sum())}\n")
    log.write(f"laws by year:\n{year[is_law].value_counts().sort_index().to_string()}\n")
    log.write(f"\nfull_title sample:\n{ft.head(5).to_string()}\n")


def main():
    for d in (PARL_DIR, NOMOS_DIR, LOG.parent):
        d.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", encoding="utf-8") as log:
        for f in (parliament, nomos):
            try:
                f(log)
            except Exception as e:
                log.write(f"\n{f.__name__} FAILED: {type(e).__name__}: {e}\n")
                print(f"{f.__name__} failed: {e}")
    print("wrote:", LOG)


if __name__ == "__main__":
    main()
