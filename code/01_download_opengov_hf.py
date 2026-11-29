#!/usr/bin/env python3
"""Step 01: download the glossAPI OpenGov deliberations v3 dataset (Hugging Face)
and write a per-ministry summary.

Dataset: glossAPI/opengov-deliberations-v3 (CC BY 4.0), archive.opengov.gr,
consultations 2009-10 to 2026-07. Access is gated: accept the conditions on
https://huggingface.co/datasets/glossAPI/opengov-deliberations-v3 and log in
once with `hf auth login` (or `huggingface-cli login`).

Usage:
    python3 01_download_opengov_hf.py            # parquet only
    python3 01_download_opengov_hf.py --with-db  # also the 1.4 GB raw SQLite
"""
import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
RAW = ROOT / "data/raw/opengov/hf_v3"
INTERIM = ROOT / "data/interim"
LOGS = ROOT / "logs"
REPO = "glossAPI/opengov-deliberations-v3"


def download(with_db):
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    wanted = [f for f in files if f.endswith(".parquet")]
    if with_db:
        wanted += [f for f in files if f.endswith(".db")]
    paths = []
    for f in wanted:
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
        print("downloaded:", p)
        paths.append(Path(p))
    return files, [p for p in paths if p.suffix == ".parquet"]


def summarise(parquet):
    df = pd.read_parquet(parquet)
    rows = []
    for _, r in df.iterrows():
        m = r["ministry"] if r["ministry"] is not None else {}
        arts = r["articles"] if r["articles"] is not None else []
        n_comments = sum(len(a["comments"]) if a["comments"] is not None else 0 for a in arts)
        rows.append({
            "ministry_code": m.get("code"),
            "ministry_name": m.get("name"),
            "start_date": r["start_date"],
            "n_articles": len(arts),
            "n_comments": n_comments,
        })
    c = pd.DataFrame(rows)
    summ = (c.groupby(["ministry_code", "ministry_name"], dropna=False)
              .agg(n_consultations=("n_articles", "size"),
                   n_articles=("n_articles", "sum"),
                   n_comments=("n_comments", "sum"),
                   first_start=("start_date", "min"),
                   last_start=("start_date", "max"))
              .reset_index()
              .sort_values("n_consultations", ascending=False))
    return df, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-db", action="store_true")
    args = ap.parse_args()
    for d in (RAW, INTERIM, LOGS):
        d.mkdir(parents=True, exist_ok=True)

    files, parquets = download(args.with_db)
    if not parquets:
        raise SystemExit(f"No parquet found. Repo files: {files}")

    # archive_version.parquet = archive.opengov.gr (2009-07/2026); OpenGov.parquet = new platform
    old_csv = INTERIM / "opengov_ministries_summary.csv"
    if old_csv.exists():
        old_csv.unlink()
    with (LOGS / "opengov_hf_summary.txt").open("w", encoding="utf-8") as log:
        log.write(f"repo files: {files}\n")
        for pq in sorted(parquets):
            df, summ = summarise(pq)
            out_csv = INTERIM / f"opengov_ministries_summary_{pq.stem}.csv"
            summ.to_csv(out_csv, index=False, encoding="utf-8")
            line = (f"{pq.name}: consultations {len(df)}, ministries {len(summ)}, "
                    f"comments {int(summ['n_comments'].sum())}")
            log.write(f"\nparquet: {pq}\ncolumns: {list(df.columns)}\n{line}\n")
            print(line)
            print("wrote:", out_csv)


if __name__ == "__main__":
    main()
