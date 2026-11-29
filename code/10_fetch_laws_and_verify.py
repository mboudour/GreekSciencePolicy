#!/usr/bin/env python3
"""Step 10: download the final laws (ΦΕΚ Α΄) of all candidate bills from the
official et.gr API and verify each consultation-law match by article-title
overlap. Works for all years (text-layer PDFs, no OCR).

API: https://api.et.gr/apiLAW/1/{year}/{law}/pdf  (free; <=100 requests/min)
Candidates: the top-3 Parliament matches of every consultation (step 05).

Outputs:
  data/raw/fek/laws/N_<law>_<year>.pdf, data/raw/fek/txt/N_<law>_<year>.txt
  data/interim/law_verification.csv         one row per consultation-candidate (upload)
  data/processed/consultation_law_link.csv  chosen law per consultation (upload)
"""
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from pypdf import PdfReader

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
FEK = ROOT / "data/raw/fek"
INTERIM, PROC = ROOT / "data/interim", ROOT / "data/processed"
URL = "https://api.et.gr/apiLAW/1/{y}/{n}/pdf"
HEADERS = {"User-Agent": "Academic research (Northwestern University; Moses.Boudourides@northwestern.edu)"}
DELAY = 1.0  # well under the 100 requests/minute limit


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def squash(s):
    return re.sub(r"[^0-9a-zα-ω]", "", norm(s).replace("ς", "σ"))


def law_and_year(phase, sub_date):
    m = re.search(r"Ν\.?\s*(\d{3,4})", str(phase))
    if not m:
        return None, None
    y = re.search(r"/\s*\d{1,2}[.\-/]\d{1,2}[.\-/]\s*((?:19|20)\d{2})", str(phase))
    year = int(y.group(1)) if y else pd.to_datetime(sub_date).year
    return int(m.group(1)), year


def cons_titles(arts):
    def clean(t):
        t = norm(t)
        t = re.sub(r"^\s*(μερος|κεφαλαιο)\s+\S+\s*", "", t)
        t = re.sub(r"^\s*αρθρο\s*[\dα-ω΄']+\s*[\.:–\-—]*\s*", "", t)
        t = re.sub(r"\(αρθρα?[^)]*\)", "", t)
        return t.strip()
    out = [squash(clean(t)) for t in arts.loc[~arts["is_heading"], "article_title"].head(80)
           if len(clean(t).split()) >= 4]
    if len(out) < 3:  # consultations posted as whole parts/chapters
        out = [squash(clean(t)) for t in arts["article_title"].head(80) if len(clean(t).split()) >= 4]
    return out


def fetch(session, n, y):
    pdf = FEK / "laws" / f"N_{n}_{y}.pdf"
    txt = FEK / "txt" / f"N_{n}_{y}.txt"
    if txt.exists():
        return txt.read_text(encoding="utf-8"), "cached"
    pdf.parent.mkdir(parents=True, exist_ok=True); txt.parent.mkdir(parents=True, exist_ok=True)
    r = session.get(URL.format(y=y, n=n), timeout=180)
    time.sleep(DELAY)
    if r.status_code != 200 or r.content[:4] != b"%PDF":
        return "", f"http {r.status_code}"
    pdf.write_bytes(r.content)
    try:
        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    except Exception as e:
        text = ""
        print("pdf error", pdf.name, e)
    txt.write_text(text, encoding="utf-8")
    return text, "ok"


def main():
    M = pd.read_csv(INTERIM / "consultation_bill_matches.csv")
    M = M[M["rank"] > 0].copy()
    M[["law_no", "law_year"]] = M.apply(lambda r: pd.Series(law_and_year(r["phase"], r["sub_date"])), axis=1)
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "order", "article_title", "is_heading"])
    s = requests.Session(); s.headers.update(HEADERS)

    cache, rows = {}, []
    laws = M.dropna(subset=["law_no"])[["law_no", "law_year"]].drop_duplicates()
    print(f"laws to fetch: {len(laws)}")
    for i, (n, y) in enumerate(laws.itertuples(index=False), start=1):
        try:
            text, status = fetch(s, int(n), int(y))
        except Exception as e:
            text, status = "", f"error {type(e).__name__}"
        cache[(int(n), int(y))] = (squash(text), status, len(text))
        if i % 25 == 0:
            print(f"fetched {i}/{len(laws)}")

    for _, r in M.iterrows():
        titles = cons_titles(A[A["consultation_id"] == r["consultation_id"]].sort_values("order"))
        if pd.isna(r["law_no"]):
            sq, status, chars = "", "no law number", 0
        else:
            sq, status, chars = cache[(int(r["law_no"]), int(r["law_year"]))]
        found = sum(1 for t in titles if t and sq and t in sq)
        rows.append({"consultation_id": r["consultation_id"], "rank": r["rank"], "law_id": r["law_id"],
                     "law_no": r["law_no"], "law_year": r["law_year"], "bill_title": r["bill_title"],
                     "sim": r["sim"], "status": status, "text_chars": chars, "n_titles": len(titles),
                     "n_found": found, "share_found": round(found / len(titles), 3) if titles else None})
    V = pd.DataFrame(rows).sort_values(["consultation_id", "rank"])
    V.to_csv(INTERIM / "law_verification.csv", index=False, encoding="utf-8")

    best = (V.sort_values(["consultation_id", "share_found", "rank"], ascending=[True, False, True])
              .groupby("consultation_id").head(1).copy())
    best["verified"] = best["share_found"].fillna(0) >= 0.3
    best.to_csv(PROC / "consultation_law_link.csv", index=False, encoding="utf-8")
    print(f"consultations: {len(best)}; verified (>=30% of article titles found in the law): "
          f"{int(best['verified'].sum())}")


if __name__ == "__main__":
    main()
