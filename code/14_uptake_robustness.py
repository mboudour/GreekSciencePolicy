#!/usr/bin/env python3
"""Step 14: robustness of comment uptake and text-quality diagnostics.

A. Uptake recomputed for n-gram length K in {4,5,6} and threshold
   MIN_SHARED in {1,2,3} (same rules as step 13, boilerplate re-estimated per K).
B. Text quality per bill (to check whether older Gazette PDFs extract worse):
   - fidelity: median share of draft-article K=5-grams recovered in the matched
     final-law article, over articles whose change is in the lowest quartile of
     the bill (articles that barely changed should be recovered almost fully)
   - share of single-letter tokens and of mixed Latin/Greek tokens in the law text

Outputs (upload both):
  data/interim/uptake_robustness.csv
  data/interim/bill_text_quality.csv
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PROC, INTERIM, TXT = ROOT / "data/processed", ROOT / "data/interim", ROOT / "data/raw/fek/txt"
KS, THRESHOLDS, DF_MAX = (4, 5, 6), (1, 2, 3), 20


def norm(s):
    s = re.sub(r"-\s*\n\s*", "", str(s or ""))
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("ς", "σ")
    return re.sub(r"[^0-9a-zα-ω]+", " ", s).strip()


def grams(words, k):
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    O = O[O["matched"] & ~O["coarse"]].copy()
    O["w_final"] = O["law_body"].map(lambda s: norm(s).split())
    O["w_draft"] = O["cons_body"].map(lambda s: norm(s).split())
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "body_text"])
    A = A[A["consultation_id"].isin(O["consultation_id"])]
    A["w"] = A["body_text"].map(lambda s: norm(s).split())
    U = pd.read_parquet(PROC / "comment_uptake.parquet")
    M = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    U = U.merge(M, on=["consultation_id", "article_id", "comment_row_id"], how="left")
    U["w"] = U["content"].map(lambda s: norm(s).split())

    for k in KS:
        gf = O["w_final"].map(lambda w: grams(w, k))
        df = Counter(g for s in gf for g in s)
        generic = {g for g, c in df.items() if c > DF_MAX}
        dv = {cid: set().union(*[grams(w, k) for w in g["w"]]) for cid, g in A.groupby("consultation_id")}
        new = {(c, a): (s - dv.get(c, set())) - generic
               for c, a, s in zip(O["consultation_id"], O["article_id"], gf)}
        counts = [len(((grams(w, k) - dv.get(c, set())) - generic) & new.get((c, a), set()))
                  for w, c, a in zip(U["w"], U["consultation_id"], U["article_id"])]
        U[f"count_k{k}"] = counts
        for t in THRESHOLDS:
            U[f"up_k{k}_t{t}"] = (U[f"count_k{k}"] >= t).astype(int)
        print(f"K={k} done")

    keep = ["consultation_id", "article_id", "comment_row_id", "category", "n_words", "government",
            "ministry_code", "sci", "n_own", "n_new_in_article", "uptake"] + \
           [c for c in U.columns if c.startswith(("count_k", "up_k"))]
    U[keep].to_csv(INTERIM / "uptake_robustness.csv", index=False, encoding="utf-8")

    # text quality per bill
    rows = []
    for cid, g in O.groupby("consultation_id"):
        low = g[g["change"] <= g["change"].quantile(0.25)]
        rec = []
        for wd, wf in zip(low["w_draft"], low["w_final"]):
            d5, f5 = grams(wd, 5), grams(wf, 5)
            if d5:
                rec.append(len(d5 & f5) / len(d5))
        n, y = int(g["law_no"].iloc[0]), int(g["law_year"].iloc[0])
        fp = TXT / f"N_{n}_{y}.txt"
        raw = fp.read_text(encoding="utf-8") if fp.exists() else ""
        toks = raw.split()
        single = np.mean([len(t) == 1 and t.isalpha() for t in toks]) if toks else np.nan
        mixed = np.mean([bool(re.search(r"[A-Za-z]", t)) and bool(re.search(r"[Α-Ωα-ωΆ-ώ]", t)) for t in toks]) if toks else np.nan
        rows.append({"consultation_id": cid, "law_no": n, "law_year": y, "government": g["government"].iloc[0],
                     "cons_year": pd.to_datetime(g["cons_start"].iloc[0]).year,
                     "fidelity_low_change": round(float(np.median(rec)), 3) if rec else np.nan,
                     "single_letter_share": round(float(single), 4), "mixed_script_share": round(float(mixed), 4)})
    pd.DataFrame(rows).to_csv(INTERIM / "bill_text_quality.csv", index=False, encoding="utf-8")
    print("wrote uptake_robustness.csv and bill_text_quality.csv")


if __name__ == "__main__":
    main()
