#!/usr/bin/env python3
"""Step 08 (OCR stage 1): OCR the first 10 pages of every scanned candidate
bill PDF (Greek, Tesseract via ocrmypdf) and re-verify the matches.

Verification for OCR text uses fuzzy matching (rapidfuzz partial_ratio >= 90)
of the consultation's article titles, since OCR introduces small errors and
only the first pages are read. Resumable: finished files are skipped.

Requires: brew install ocrmypdf tesseract-lang ; pip3 install rapidfuzz

Outputs:
  data/raw/parliament/bill_txt_ocr10/<law_id>.txt
  data/interim/match_verification_ocr10.csv      (upload)
  data/processed/consultation_bill_link.csv      updated (upload)
"""
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
RAW = ROOT / "data/raw/parliament"
INTERIM, PROC = ROOT / "data/interim", ROOT / "data/processed"
OCR_DIR = RAW / "bill_txt_ocr10"
PAGES = "1-10"


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def squash(s):
    return re.sub(r"[^0-9a-zα-ω]", "", norm(s).replace("ς", "σ"))


def cons_titles(arts):
    out = []
    for t in arts.loc[~arts["is_heading"], "article_title"].head(80):
        t = re.sub(r"^\s*αρθρο\s*[\dα-ω΄']+\s*[\.:–\-—]*\s*", "", norm(t))
        if len(t.split()) >= 4:
            out.append(squash(t))
    return out


def ocr(lid):
    out_txt = OCR_DIR / f"{lid}.txt"
    if out_txt.exists():
        return out_txt.read_text(encoding="utf-8")
    pdf = RAW / "bill_pdfs" / f"{lid}.pdf"
    if not pdf.exists():
        return ""
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["ocrmypdf", "-l", "ell", "--force-ocr", "--pages", PAGES, "--output-type", "pdf",
               "--sidecar", str(out_txt), "--quiet", str(pdf), str(Path(tmp) / "o.pdf")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("ocr error", lid, r.stderr[-300:])
            out_txt.write_text("", encoding="utf-8")
    return out_txt.read_text(encoding="utf-8")


def main():
    V = pd.read_csv(INTERIM / "match_verification.csv")
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "order", "article_title", "is_heading"])
    todo = V[V["text_chars"] < 2000]
    ids = todo["law_id"].unique()
    print(f"scanned candidate bills to OCR (first 10 pages): {len(ids)}")
    texts = {}
    for i, lid in enumerate(ids, start=1):
        texts[lid] = squash(ocr(lid))
        if i % 10 == 0:
            print(f"OCR done: {i}/{len(ids)}")

    rows = []
    for _, r in todo.iterrows():
        sq = texts.get(r["law_id"], "")
        titles = cons_titles(A[A["consultation_id"] == r["consultation_id"]].sort_values("order"))
        found = sum(1 for t in titles if sq and fuzz.partial_ratio(t, sq) >= 90) if sq else 0
        rows.append({**r.to_dict(), "ocr_chars": len(sq), "n_found_ocr": found,
                     "share_found_ocr": round(found / len(titles), 3) if titles else None})
    O = pd.DataFrame(rows)
    O.to_csv(INTERIM / "match_verification_ocr10.csv", index=False, encoding="utf-8")

    # combine: text-layer rows use exact share; OCR rows use fuzzy count on first 10 pages
    V = V.merge(O[["consultation_id", "law_id", "ocr_chars", "n_found_ocr", "share_found_ocr"]],
                on=["consultation_id", "law_id"], how="left")
    V["evidence"] = V["n_found"].where(V["text_chars"] >= 2000, V["n_found_ocr"]).fillna(0)
    V["source"] = V["text_chars"].ge(2000).map({True: "text", False: "ocr10"})
    best = (V.sort_values(["consultation_id", "evidence", "rank"], ascending=[True, False, True])
              .groupby("consultation_id").head(1).copy())
    best["verified"] = ((best["source"] == "text") & (best["share_found"].fillna(0) >= 0.3)) | \
                       ((best["source"] == "ocr10") & (best["n_found_ocr"].fillna(0) >= 3))
    old = pd.read_csv(PROC / "consultation_bill_link.csv")[["consultation_id", "confident_title_match"]]
    best = best.merge(old, on="consultation_id", how="left")
    best.to_csv(PROC / "consultation_bill_link.csv", index=False, encoding="utf-8")
    print(f"consultations: {len(best)}; verified: {int(best['verified'].sum())} "
          f"(text {int((best['verified'] & (best['source'] == 'text')).sum())}, "
          f"ocr {int((best['verified'] & (best['source'] == 'ocr10')).sum())})")


if __name__ == "__main__":
    main()
