#!/usr/bin/env python3
"""Step 22: checks added in the fifth revision that need the comment, draft and law texts.

  1. Commenter type from the full comment text, next to the opening/closing-window rule of step 12.
  2. Exact and near-duplicate comments (normalized text; word 5-gram Jaccard >= 0.8 within a consultation).
  3. Gazette furniture: law texts cut at the promulgation formula and cleaned of page headers and footers,
     the law re-split, and change and uptake recomputed for the matched articles.
  4. Law isolation: position of the law's own heading relative to the first accepted Article 1.
  5. Science/HE flag against science terms in the draft article body.
  6. Case file for close reading: the academic-organization positives and a stratified random sample of
     other positives (comment text, draft article, final article, shared 5-grams).

Inputs : data/processed/{comments, articles, article_outcomes_v2, comment_uptake, comments_classified}.parquet,
         data/raw/fek/txt/N_<law>_<year>.txt
Outputs: data/interim/round5_comment_checks.csv, data/interim/round5_article_checks.csv,
         data/interim/round5_law_checks.csv  (no texts; public)
         logs/round5_cases.csv                (texts; not public)
"""
import hashlib, importlib.util, re, sys, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, LOGS, TXT = ROOT / "data/processed", ROOT / "data/interim", ROOT / "logs", ROOT / "data/raw/fek/txt"
LOGS.mkdir(exist_ok=True)


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fname)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


s02, s11, s12, s13 = (load("s02", "02_flag_science_articles.py"), load("s11", "11_align_articles.py"),
                      load("s12", "12_classify_commenters.py"), load("s13", "13_comment_uptake.py"))
MANUAL = {211778: "acad_institution", 378984: "acad_institution", 292739: "acad_union"}

# ---------- 3. Gazette furniture ----------
PROMULGATION = re.compile(r"Παραγγέλλομε\s+τη\s+δημοσίευση", re.I)
HEADER = re.compile(r"^.*ΕΦΗΜΕΡΙ\S*\s+T?\s*ΗΣ\s+ΚΥΒΕΡΝΗΣΕΩΣ.*$|Τεύχος\s+[AΑ]['’΄]?\s*\d+/\d{1,2}\.\d{1,2}\.\d{4}\S*"
                    r"|^\s*\*\d{10,}\*\s*$|^\s*ΤΕΥΧΟΣ ΠΡΩΤΟ.*$", re.M)


def clean_law2(text):
    m = PROMULGATION.search(text)
    text = text[:m.start()] if m else text
    return HEADER.sub("\n", text)


def split_law2(text):
    return s11.split_law(clean_law2(text))


def law_heading_check(text, n):
    t = unicodedata.normalize("NFC", text)
    mh = re.search(rf"[NΝ][OΟ][MΜ][OΟ]Σ\s+Υ[ΠP]['’΄]?\s*ΑΡΙΘΜ\.?\s*{n}\b", t)
    heads = [m.start() for m in re.finditer(r"(?m)^\s*Άρθρο\s+1\s*$", t)]
    return (mh.start() if mh else -1), (heads[0] if heads else -1), len(re.findall(r"[NΝ][OΟ][MΜ][OΟ]Σ\s+Υ[ΠP]['’΄]?\s*ΑΡΙΘΜ", t))


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    U = pd.read_parquet(PROC / "comment_uptake.parquet")
    C = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    C = C.merge(U[["consultation_id", "article_id", "comment_row_id", "category", "uptake", "uptake_count"]],
                on=["consultation_id", "article_id", "comment_row_id"], how="inner")
    C["category"] = [MANUAL.get(i, c) for i, c in zip(C.comment_row_id, C.category)]

    # 1. full-text classification (outcome-blind: uses the text only)
    def classify_full(text):
        t = s12.norm(text)
        solo = bool(s12.FIRST.search(t)) and not s12.COLLECTIVE.search(t)
        for cat, rx in s12.COMPILED:
            if solo and cat in ("acad_institution", "acad_union"):
                continue
            if rx.search(t):
                return cat
        return "individual"
    C["cat_full"] = C.content.map(classify_full)

    # 2. duplicates
    C["ntext"] = C.content.map(s13.norm)
    C["hash"] = [hashlib.md5(t.encode()).hexdigest()[:12] for t in C.ntext]
    C["exact_grp"] = C.groupby(["consultation_id", "hash"]).ngroup()
    hv = HashingVectorizer(analyzer=lambda s: [" ".join(w[i:i + 5]) for w in [s.split()] for i in range(max(len(w) - 4, 1))],
                           n_features=2 ** 22, alternate_sign=False, norm=None, binary=True)
    near = np.arange(len(C))
    for cid, idx in C.groupby("consultation_id").indices.items():
        X = csr_matrix(hv.transform(C.ntext.iloc[idx]))
        sz = np.asarray(X.sum(1)).ravel()
        I = (X @ X.T).tocoo()
        par = {i: i for i in range(len(idx))}
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for i, j, v in zip(I.row, I.col, I.data):
            if i < j and v / (sz[i] + sz[j] - v) >= 0.8:
                par[f(j)] = f(i)
        near[idx] = idx[[f(i) for i in range(len(idx))]]
    C["near_grp"] = near

    # 3-4. furniture-cleaned law texts
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "body_text"])
    Om = O[O.matched & ~O.coarse].copy()
    laws, lawrows = {}, []
    for (n, y), g in O.groupby(["law_no", "law_year"]):
        fp = TXT / f"N_{int(n)}_{int(y)}.txt"
        if not fp.exists():
            continue
        raw = fp.read_text(encoding="utf-8")
        old, new = s11.split_law(raw), split_law2(raw)
        laws[(n, y)] = {a["law_art_no"]: a["law_body"] for a in new}
        hpos, a1pos, nlaws = law_heading_check(raw, int(n))
        oldb = {a["law_art_no"]: a["law_body"] for a in old}
        lawrows.append({"law_no": n, "law_year": y, "coarse": bool(g.coarse.iloc[0]), "n_old": len(old), "n_new": len(new),
                        "last_old_chars": len(old[-1]["law_body"]) if old else 0,
                        "last_new_chars": len(new[-1]["law_body"]) if new else 0,
                        "chars_removed": sum(len(oldb.get(k, "")) - len(v) for k, v in laws[(n, y)].items()),
                        "own_heading_pos": hpos, "first_art1_pos": a1pos, "n_law_headings": nlaws})
    L = pd.DataFrame(lawrows)
    Om["law_body2"] = [laws.get((n, y), {}).get(int(k)) for n, y, k in zip(Om.law_no, Om.law_year, Om.law_art_no)]
    Om["change2"] = [round(s11.change(c, b), 3) if isinstance(b, str) else np.nan for c, b in zip(Om.cons_body, Om.law_body2)]
    Om["g_final2"] = Om.law_body2.fillna("").map(s13.grams)
    from collections import Counter
    df = Counter(g for s in Om.g_final2 for g in s)
    generic = {g for g, c in df.items() if c > s13.DF_MAX}
    dv = {cid: set().union(*[s13.grams(b) for b in g.body_text.fillna("")])
          for cid, g in A[A.consultation_id.isin(Om.consultation_id)].groupby("consultation_id")}
    new_by = {(r.consultation_id, r.article_id): (r.g_final2 - dv.get(r.consultation_id, set())) - generic
              for r in Om.itertuples()}
    C["own"] = [(s13.grams(t) - dv.get(c, set())) - generic for t, c in zip(C.content, C.consultation_id)]
    C["shared2"] = [own & new_by.get((c, a), set()) for own, c, a in zip(C.own, C.consultation_id, C.article_id)]
    C["uptake_count2"] = C.shared2.map(len)

    # 5. science terms in draft body
    Om_all = O[~O.coarse].copy()
    Om_all["body_sci_hits"] = [len(re.findall(s02.PATTERNS["higher_ed"], s02.EXCLUDE.sub(" ", s02.norm(b)))) +
                               len(re.findall(s02.PATTERNS["research"], s02.EXCLUDE.sub(" ", s02.norm(b))))
                               for b in Om_all.cons_body.fillna("")]
    art = Om_all[["consultation_id", "article_id", "sci", "body_len", "body_sci_hits", "matched", "change"]].merge(
        Om[["consultation_id", "article_id", "change2"]], on=["consultation_id", "article_id"], how="left")

    # outputs without texts
    C[["consultation_id", "article_id", "comment_row_id", "category", "cat_full", "exact_grp", "near_grp",
       "uptake_count", "uptake_count2"]].to_csv(INTERIM / "round5_comment_checks.csv", index=False)
    art.to_csv(INTERIM / "round5_article_checks.csv", index=False)
    L.to_csv(INTERIM / "round5_law_checks.csv", index=False)

    # 6. case file
    C["grp"] = np.where(C.category.isin(["acad_institution", "acad_union"]), "acad_org", C.category)
    pos = C[C.uptake]
    samp = pd.concat([pos[pos.grp == "acad_org"]] +
                     [g.sample(min(10, len(g)), random_state=20261226) for k, g in pos[pos.grp != "acad_org"].groupby("grp")])
    meta = Om.set_index(["consultation_id", "article_id"])[["law_no", "law_year", "law_art_no", "article_title", "cons_body", "law_body2"]]
    samp = samp.join(meta, on=["consultation_id", "article_id"])
    samp["shared"] = samp.shared2.map(lambda s: " | ".join(sorted(s)))
    samp[["grp", "category", "consultation_id", "article_id", "comment_row_id", "law_no", "law_year", "law_art_no",
          "article_title", "shared", "content", "cons_body", "law_body2"]].to_csv(LOGS / "round5_cases.csv", index=False)

    # summary on screen
    print("comments", len(C), "| window vs full-text agreement %.3f" % (C.category == C.cat_full).mean())
    print(pd.crosstab(C.category, C.cat_full))
    print("exact groups", C.exact_grp.nunique(), "near groups", C.near_grp.nunique())
    print("uptake changed by furniture cleaning:", int(((C.uptake_count >= 2) != (C.uptake_count2 >= 2)).sum()))
    print(L.describe().round(1).to_string())
    print("cases:", samp.grp.value_counts().to_dict())


if __name__ == "__main__":
    main()
