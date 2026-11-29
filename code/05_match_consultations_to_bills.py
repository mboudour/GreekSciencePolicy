#!/usr/bin/env python3
"""Step 05: match each analysis consultation (bill with >=1 science/HE article)
to its bill on hellenicparliament.gr.

Candidates: listing rows of type Νόμος / Σχέδιο νόμου submitted between 7 days
before and 365 days after the consultation closed. Score: maximum character
n-gram TF-IDF cosine between the (truncated) parliamentary title and segments of
the consultation (title, minister's message sentences, article titles), plus a
bonus for a matching ministry and a small penalty per day of delay.

Output: data/interim/consultation_bill_matches.csv (top 3 per consultation; upload)
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PROC, INTERIM = ROOT / "data/processed", ROOT / "data/interim"

MINISTRY = {  # opengov code -> stems of parliamentary ministry names (accent-free)
    "ypepth": r"παιδει", "ypoian": r"αναπτυξ|οικονομιας", "yyka": r"υγει",
    "ministryofjustice": r"δικαιοσ", "minfin": r"οικονομικ", "mindefence": r"αμυν",
    "digitalandbrief": r"ψηφιακ|επικρατει", "ypaat": r"αγροτ|γεωργ", "cultureathl": r"πολιτισ",
    "ypes": r"εσωτερικ", "yme": r"υποδομ|μεταφορ", "minenv": r"περιβαλλ", "minlab": r"εργασ|απασχολ",
    "yptp": r"προστασι|δημοσιας ταξης", "minreform": r"διοικητικ|εσωτερικ",
    "civilprotection": r"κλιματικ", "immigration": r"μεταναστ", "koinsynoik": r"κοινωνικ",
    "ynanp": r"ναυτιλ",
}
GENERIC = re.compile(r"^(ολοκληρωση|εκθεση|ληξη|δημοσια|τελικο)\b")


def norm(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def segments(c, arts):
    segs = [norm(c["title"])]
    msg = norm(c["start_minister_message"])
    segs += [x.strip() for x in re.split(r"[.;·\n«»\"]", msg) if len(x.strip()) > 25][:40]
    segs += [norm(t) for t in arts["article_title"].head(40)]
    return [s for s in segs if s and not GENERIC.match(s) or len(s) > 60]


def main():
    summ = pd.read_csv(INTERIM / "sci_consultation_summary.csv")
    keep = summ[summ["doc_types"].fillna("").str.contains("law_draft|analysis")]["consultation_id"]
    C = pd.read_parquet(PROC / "consultations.parquet")
    C = C[C["consultation_id"].isin(keep)]
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "order", "article_title"])

    L = pd.read_csv(INTERIM / "parliament_listing.csv")
    cells = L["cells"].fillna("").str.split(r" \|\| ", expand=True, regex=True)
    L["bill_title"] = cells[0].str.replace(r"\.\.\.$", "", regex=True).str.strip()
    L["bill_type"], L["ministry"], L["phase"] = cells[1], cells[5], cells[6]
    L["sub_date"] = pd.to_datetime(cells[2], dayfirst=True, errors="coerce")
    L["vote_date"] = pd.to_datetime(cells[3], dayfirst=True, errors="coerce")
    L = L[L["bill_type"].isin(["Νόμος", "Σχέδιο νόμου"]) & L["sub_date"].notna()].copy()
    L["t_norm"] = L["bill_title"].map(norm)
    L["m_norm"] = L["ministry"].map(norm)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    all_segs = {}
    for _, c in C.iterrows():
        all_segs[c["consultation_id"]] = segments(c, A[A["consultation_id"] == c["consultation_id"]].sort_values("order"))
    vec.fit(list(L["t_norm"]) + [s for v in all_segs.values() for s in v])

    out = []
    for _, c in C.iterrows():
        end = pd.to_datetime(c["end_date"])
        cand = L[(L["sub_date"] >= end - pd.Timedelta(days=7)) & (L["sub_date"] <= end + pd.Timedelta(days=365))]
        segs = all_segs[c["consultation_id"]]
        if cand.empty or not segs:
            out.append({"consultation_id": c["consultation_id"], "rank": 0}); continue
        S = (vec.transform(cand["t_norm"]) @ vec.transform(segs).T).toarray()
        sim = S.max(axis=1)
        pat = MINISTRY.get(c["ministry_code"])
        mmatch = cand["m_norm"].str.contains(pat).to_numpy() if pat else np.zeros(len(cand), bool)
        gap = (cand["sub_date"] - end).dt.days.clip(lower=0).to_numpy()
        score = sim + 0.10 * mmatch - 0.0005 * gap
        for rank, i in enumerate(np.argsort(-score)[:3], start=1):
            r = cand.iloc[i]
            out.append({
                "consultation_id": c["consultation_id"], "rank": rank,
                "ministry_code": c["ministry_code"], "cons_end": end.date(),
                "cons_title": str(c["title"])[:120], "law_id": r["law_id"],
                "bill_title": r["bill_title"], "bill_ministry": r["ministry"],
                "sub_date": r["sub_date"].date(), "phase": r["phase"],
                "sim": round(float(sim[i]), 3), "ministry_match": bool(mmatch[i]),
                "gap_days": int(gap[i]), "score": round(float(score[i]), 3),
            })
    M = pd.DataFrame(out)
    M.to_csv(INTERIM / "consultation_bill_matches.csv", index=False, encoding="utf-8")
    top = M[M["rank"] == 1]
    print(f"consultations: {len(C)}; with a top match: {len(top)}; "
          f"top sim >= 0.5: {(top['sim'] >= 0.5).sum()}")


if __name__ == "__main__":
    main()
