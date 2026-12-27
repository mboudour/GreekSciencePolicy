#!/usr/bin/env python3
"""Step 11: article-level outcome dataset (consultation draft -> final law).

For each verified consultation-law pair:
  1. Split the law text (ΦΕΚ) into articles by a sequential parse of
     "Άρθρο k" headings (k = 1, 2, 3, ...; quoted amended texts are skipped
     because only the next expected number is accepted).
  2. Align consultation articles to law articles: score = mean of title and
     body TF-IDF (char 3-5 gram) cosine; optimal one-to-one assignment
     (Hungarian); pairs with score < MIN_SCORE count as deleted.
  3. Change of a matched article = 1 - Jaccard similarity of word 3-shingles
     of the normalised bodies (0 = identical, 1 = completely rewritten).

Consultations posted as whole parts/chapters (fewer than 3 article-level
entries with text) are kept at bill level but flagged coarse.

Outputs:
  data/processed/article_outcomes.parquet   one row per consultation article
  data/interim/article_outcomes.csv         same, without texts (upload)
  data/interim/alignment_summary.csv        one row per bill (upload)
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, TXT = ROOT / "data/processed", ROOT / "data/interim", ROOT / "data/raw/fek/txt"
MIN_SCORE = 0.30
GOVERNMENTS = [  # (start date, label)
    ("2009-10-06", "Papandreou"), ("2011-11-11", "Papademos"), ("2012-05-17", "Caretaker2012"),
    ("2012-06-20", "Samaras"), ("2015-01-26", "Tsipras"), ("2015-08-27", "Caretaker2015"),
    ("2015-09-21", "Tsipras"), ("2019-07-08", "Mitsotakis"), ("2023-05-25", "Caretaker2023"),
    ("2023-06-26", "Mitsotakis"),
]
NOISE = re.compile(r"^\s*(ΕΦΗΜΕΡΙ[ΣΔ]\w* ΤΗΣ ΚΥΒΕΡΝΗΣΕΩΣ.*|ΤΕΥΧΟΣ ΠΡΩΤΟ.*|\d{1,5}\s*$|\*\d+\*\s*$)", re.M)
END = re.compile(r"\n\s*(Ο|Η) ΠΡΟΕΔΡΟΣ ΤΗΣ ΔΗΜΟΚΡΑΤΙΑΣ\s*\n")


def norm(s):
    s = unicodedata.normalize("NFD", str(s or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.replace("ς", "σ")).strip()


PROMULGATION = re.compile(r"Παραγγέλλομε\s+τη\s+δημοσίευση", re.I)   # formula that ends every law
HEADER = re.compile(r"^.*ΕΦΗΜΕΡΙ\S*\s+T?\s*ΗΣ\s+ΚΥΒΕΡΝΗΣΕΩΣ.*$|Τεύχος\s+[AΑ]['’΄]?\s*\d+/\d{1,2}\.\d{1,2}\.\d{4}\S*"
                    r"|^\s*\*\d{10,}\*\s*$|^\s*ΤΕΥΧΟΣ ΠΡΩΤΟ.*$", re.M)                 # page headers and footers


def clean_law(text):
    m = PROMULGATION.search(text)
    text = text[:m.start()] if m else text             # drop signatures, seal and printing-house text
    text = HEADER.sub("\n", text)
    text = re.sub(r"-\s*\n\s*", "", text)          # hyphenated line breaks
    return NOISE.sub("", text)


def split_law(text):
    """Sequential parse: accept 'Άρθρο k' (own line or line start) only for the next k."""
    text = clean_law(text)
    m_end = END.search(text)
    body = text[:m_end.start()] if m_end else text
    heads = [(m.start(), int(m.group(1))) for m in
             re.finditer(r"(?m)^\s*Άρθρο\s+(\d{1,3})\s*$", body)]
    seq, k, last = [], 1, -1
    # the body (not the table of contents) is where headings stand alone on a line;
    # restart the sequence if article 1 reappears (table of contents vs body)
    for pos, num in heads:
        if num == 1 and seq and len(seq) < 3:
            seq, k = [], 1
        if num == k and pos > last:
            seq.append(pos); last = pos; k += 1
    arts = []
    for i, pos in enumerate(seq):
        seg = body[pos: seq[i + 1] if i + 1 < len(seq) else len(body)]
        seg = re.sub(r"^\s*Άρθρο\s+\d+\s*", "", seg)
        m = re.search(r"\n\s*1\.\s", seg)
        title = seg[: m.start()] if m and m.start() < 400 else seg[:200]
        arts.append({"law_art_no": i + 1, "law_title": " ".join(title.split()), "law_body": seg})
    return arts


def shingles(s, k=3):
    w = s.split()
    return {" ".join(w[i:i + k]) for i in range(max(len(w) - k + 1, 1))}


def change(a, b):
    A, B = shingles(norm(a)), shingles(norm(b))
    return 1 - len(A & B) / len(A | B) if A | B else np.nan


def government(d):
    d = pd.to_datetime(d)
    label = None
    for start, g in GOVERNMENTS:
        if d >= pd.Timestamp(start):
            label = g
    return label


def strip_title(t):
    t = norm(t)
    t = re.sub(r"^\s*(μεροσ|κεφαλαιο)\s+\S+\s*", "", t)
    return re.sub(r"^\s*αρθρο\s*[\dα-ω΄']+\s*[\.:–\-—]*\s*", "", t)


def main():
    L = pd.read_csv(PROC / "consultation_law_link.csv")
    L = L[L["verified"]].copy()
    C = pd.read_parquet(PROC / "consultations.parquet")
    A = pd.read_parquet(PROC / "articles.parquet")
    out, summ = [], []
    for _, r in L.iterrows():
        cid, n, y = r["consultation_id"], int(r["law_no"]), int(r["law_year"])
        c = C[C["consultation_id"] == cid].iloc[0]
        arts = A[(A["consultation_id"] == cid)].sort_values("order")
        body_ok = arts["body_text"].fillna("").str.len() > 50
        ca = arts[~arts["is_heading"] & body_ok]
        coarse = len(ca) < 3
        if coarse:
            ca = arts[body_ok]
        fp = TXT / f"N_{n}_{y}.txt"
        law = split_law(fp.read_text(encoding="utf-8")) if fp.exists() else []
        base = {"consultation_id": cid, "law_no": n, "law_year": y, "ministry_code": c["ministry_code"],
                "cons_start": c["start_date"], "cons_end": c["end_date"],
                "government": government(c["start_date"]), "coarse": coarse}
        if not law or ca.empty:
            summ.append({**base, "n_cons_articles": len(ca), "n_law_articles": len(law), "parse_ok": False})
            continue
        ct = [strip_title(t) for t in ca["article_title"]]
        cb = [norm(b) for b in ca["body_text"].fillna("")]
        lt = [norm(a["law_title"]) for a in law]
        lb = [norm(a["law_body"]) for a in law]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=200000)
        vec.fit(ct + cb + lt + lb)
        S = 0.5 * (vec.transform(ct) @ vec.transform(lt).T).toarray() + \
            0.5 * (vec.transform(cb) @ vec.transform(lb).T).toarray()
        ri, cj = linear_sum_assignment(-S)
        match = {i: (j, S[i, j]) for i, j in zip(ri, cj) if S[i, j] >= MIN_SCORE}
        for i, (_, a) in enumerate(ca.iterrows()):
            j, sc = match.get(i, (None, S[i].max() if S.shape[1] else 0))
            matched = j is not None
            out.append({**base, "article_id": a["article_id"], "order": a["order"],
                        "article_title": a["article_title"], "n_comments": a["n_comments"],
                        "sci": a["sci"], "sci_higher_ed": a["sci_higher_ed"], "sci_research": a["sci_research"],
                        "body_len": len(cb[i].split()), "matched": matched, "match_score": round(float(sc), 3),
                        "law_art_no": law[j]["law_art_no"] if matched else None,
                        "law_title": law[j]["law_title"][:200] if matched else None,
                        "change": round(change(a["body_text"], law[j]["law_body"]), 3) if matched else None,
                        "deleted": not matched,
                        "cons_body": a["body_text"], "law_body": law[j]["law_body"] if matched else None})
        n_m = len(match)
        summ.append({**base, "n_cons_articles": len(ca), "n_law_articles": len(law), "parse_ok": True,
                     "n_matched": n_m, "n_deleted": len(ca) - n_m, "n_new_in_law": len(law) - n_m,
                     "mean_change_matched": round(float(np.mean([change(ca.iloc[i]["body_text"], law[j]["law_body"])
                                                                for i, (j, _) in match.items()])), 3) if n_m else None})
    O, Sm = pd.DataFrame(out), pd.DataFrame(summ)
    O.to_parquet(PROC / "article_outcomes.parquet", index=False)
    O.drop(columns=["cons_body", "law_body"]).to_csv(INTERIM / "article_outcomes.csv", index=False, encoding="utf-8")
    Sm.to_csv(INTERIM / "alignment_summary.csv", index=False, encoding="utf-8")
    print(f"bills: {len(Sm)} (parsed {int(Sm['parse_ok'].sum())}, coarse {int(Sm['coarse'].sum())}); "
          f"articles: {len(O)}; matched {int(O['matched'].sum()) if len(O) else 0}; "
          f"science/HE articles: {int(O['sci'].sum()) if len(O) else 0}")


if __name__ == "__main__":
    main()
