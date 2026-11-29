#!/usr/bin/env python3
"""Step 20: checks for the pooled analysis (article-level comments + the six consultations posted by part).

A. Measurement robustness for the six consultations: uptake counts for 4-, 5- and 6-word sequences
   (thresholds 1-3), built exactly as in scripts 14 and 19 (part-level units).
B. Rule-based classification (as in script 17) of all academic-organization positives in the six
   consultations and of up to 300 other positives there (seed 1), with matched phrases and context.
C. Drafting-form indicators for every comment in the pooled uptake sample.

Inputs : data/processed/{article_outcomes_v2, articles, comments, comments_classified}.parquet,
         data/interim/{comment_uptake, comment_uptake_coarse}.csv, data/raw/fek/txt
Outputs: data/interim/coarse_robustness.csv          (upload)
         data/interim/drafting_form.csv              (upload)
         data/interim/coarse_positives_audit.csv     (upload)
         outputs/tables/coarse_validation_summary.txt (upload)
"""
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, TXT, TAB = ROOT / "data/processed", ROOT / "data/interim", ROOT / "data/raw/fek/txt", ROOT / "outputs/tables"
KS, THRESHOLDS, DF_MAX, MIN_SHARED, MIN_SCORE = (4, 5, 6), (1, 2, 3), 20, 2, 0.30


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s11, s17, s19 = load("s11", "11_align_articles.py"), load("s17", "17_validation.py"), load("s19", "19_coarse_split.py")
words = s17.words


def g(w, k):
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    coarse_ids = sorted(O.loc[O["coarse"], "consultation_id"].unique())
    L = O.drop_duplicates("consultation_id").set_index("consultation_id")
    A = pd.read_parquet(PROC / "articles.parquet")
    M = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    Om = O[O["matched"] & ~O["coarse"]].copy()
    Om["w_final"] = Om["law_body"].map(words)

    # ---- part-level units of the six consultations (same alignment as script 19) ----
    unit_fw, draft_w, law_w = {}, {}, {}
    for cid in coarse_ids:
        n, y = int(L.loc[cid, "law_no"]), int(L.loc[cid, "law_year"])
        law = s11.split_law((TXT / f"N_{n}_{y}.txt").read_text(encoding="utf-8"))
        parts = A[A["consultation_id"] == cid].sort_values("order")
        parts = parts[parts["body_text"].fillna("").str.len() > 50]
        sub, k_next = [], None
        for _, p in parts.iterrows():
            arts, k_next = s19.split_part(p["body_text"], k_next)
            sub += [{"part_id": p["article_id"], "title": t, "body": b} for _, t, b in arts]
        draft_w[cid] = [words(b) for b in parts["body_text"].fillna("")]
        law_w[cid] = [words(a["law_body"]) for a in law]
        if not sub or not law:
            continue
        st = [s11.strip_title(x["title"]) for x in sub]
        sb = [s11.norm(x["body"]) for x in sub]
        lt = [s11.norm(a["law_title"]) for a in law]
        lb = [s11.norm(a["law_body"]) for a in law]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=200000).fit(st + sb + lt + lb)
        S = 0.5 * (vec.transform(st) @ vec.transform(lt).T).toarray() + 0.5 * (vec.transform(sb) @ vec.transform(lb).T).toarray()
        ri, cj = linear_sum_assignment(-S)
        match = {i: j for i, j in zip(ri, cj) if S[i, j] >= MIN_SCORE}
        for pid in parts["article_id"]:
            idx = [i for i, x in enumerate(sub) if x["part_id"] == pid and i in match]
            if idx:
                unit_fw[(cid, pid)] = [law_w[cid][match[i]] for i in idx]

    Cc = pd.read_csv(INTERIM / "comment_uptake_coarse.csv")
    Cc = Cc.merge(M, on=["consultation_id", "article_id", "comment_row_id"], how="left")
    Cc["w"] = Cc["content"].map(words)

    # ---- A. robustness counts ----
    gen5 = None
    for k in KS:
        df = Counter(x for w in Om["w_final"] for x in g(w, k))
        generic = {x for x, c in df.items() if c > DF_MAX}
        if k == 5:
            gen5 = generic
        dv = {cid: set().union(*[g(w, k) for w in ws]) for cid, ws in draft_w.items()}
        new = {u: (set().union(*[g(w, k) for w in fws]) - dv[u[0]]) - generic for u, fws in unit_fw.items()}
        Cc[f"count_k{k}"] = [len(((g(w, k) - dv[c]) - generic) & new.get((c, a), set()))
                             for w, c, a in zip(Cc["w"], Cc["consultation_id"], Cc["article_id"])]
        for t in THRESHOLDS:
            Cc[f"up_k{k}_t{t}"] = (Cc[f"count_k{k}"] >= t).astype(int)
        print(f"K={k} done")
    keep = ["consultation_id", "article_id", "comment_row_id", "category"] + [c for c in Cc.columns if c.startswith(("count_k", "up_k"))]
    Cc[keep].to_csv(INTERIM / "coarse_robustness.csv", index=False, encoding="utf-8")

    # ---- B. rule-based classification of positives in the six consultations ----
    dv5 = {cid: set().union(*[g(w, 5) for w in ws]) for cid, ws in draft_w.items()}
    new5 = {u: (set().union(*[g(w, 5) for w in fws]) - dv5[u[0]]) - gen5 for u, fws in unit_fw.items()}
    law_of = defaultdict(set)
    for c, w in zip(Om["consultation_id"], Om["w_final"]):
        for x in g(w, 5):
            law_of[x].add(c)
    for cid, ws in law_w.items():
        for w in ws:
            for x in g(w, 5):
                law_of[x].add(cid)
    Cc["own"] = [(g(w, 5) - dv5[c]) - gen5 for w, c in zip(Cc["w"], Cc["consultation_id"])]
    acad = Cc["category"].isin(["acad_institution", "acad_union"])
    pos = Cc[Cc["uptake"].astype(bool)]
    sel = pd.concat([pos[acad.loc[pos.index]],
                     pos[~acad.loc[pos.index]].sample(n=min(300, int((~acad.loc[pos.index]).sum())), random_state=1)])
    by_law = defaultdict(list)
    for r in Cc.itertuples():
        by_law[r.consultation_id].append((r.comment_row_id, r.own))
    rows = []
    for r in sel.itertuples():
        u = (r.consultation_id, r.article_id)
        matched = r.own & new5.get(u, set())
        sp_c = s17.spans(r.w, matched)
        longest = max((j - i for i, j in sp_c), default=0)
        other_law = np.mean([len(law_of[x] - {r.consultation_id}) > 0 for x in matched]) if matched else 0.0
        shared = sum(1 for cid, own in by_law[r.consultation_id] if cid != r.comment_row_id and len(own & matched) >= MIN_SHARED)
        ctx = " ".join(" ".join(r.w[max(0, i - 40):i]) for i, j in sp_c)
        whole = " ".join(r.w)
        prop = bool(s17.PROPOSAL.search(ctx)) or bool(s17.PROPOSAL.search(whole[:300]))
        dele = bool(s17.DELETE.search(ctx))
        lawref = bool(s17.LAWREF.search(ctx))
        if dele:
            code = "contrary_or_deletion_request"
        elif other_law >= 0.5 or lawref:
            code = "statutory_quotation"
        elif shared >= 2:
            code = "shared_wording"
        elif prop and longest >= 8:
            code = "proposal_cued_overlap"
        elif longest >= 8:
            code = "substantial_reuse_no_cue"
        else:
            code = "short_overlap"
        fin = []
        for fw in unit_fw.get(u, []):
            for i, j in s17.spans(fw, matched)[:2]:
                fin.append(" ".join(fw[max(0, i - 15):j + 15]))
        rows.append({"group": "acad_org" if r.category in ("acad_institution", "acad_union") else r.category,
                     "category": r.category, "consultation_id": r.consultation_id, "article_id": r.article_id,
                     "comment_row_id": r.comment_row_id, "uptake_count": r.uptake_count, "n_spans": len(sp_c),
                     "longest_span_words": longest, "share_in_other_laws": round(other_law, 3),
                     "other_comments_sharing": shared, "proposal_cue": prop, "deletion_cue": dele,
                     "law_reference": lawref, "code": code,
                     "matched_phrases": " | ".join(" ".join(r.w[i:j]) for i, j in sp_c),
                     "final_context": " … ".join(fin[:3]),
                     "comment_excerpt": str(r.content)[:1500].replace("\n", " ")})
    B = pd.DataFrame(rows)
    B.to_csv(INTERIM / "coarse_positives_audit.csv", index=False, encoding="utf-8")

    # ---- C. drafting form for every comment in the pooled sample ----
    U = pd.read_csv(INTERIM / "comment_uptake.csv")[["consultation_id", "article_id", "comment_row_id"]]
    P = pd.concat([U, Cc[["consultation_id", "article_id", "comment_row_id"]]], ignore_index=True)
    P = P.merge(M, on=["consultation_id", "article_id", "comment_row_id"], how="left")
    wh = P["content"].map(lambda s: " ".join(words(s)))
    P["f_prop"] = wh.str.contains(s17.PROPOSAL).astype(int)
    P["f_artref"] = wh.str.contains(s17.ARTREF).astype(int)
    P["f_quote"] = P["content"].fillna("").str.contains(r"[«\"“]").astype(int)
    P["f_lawref"] = wh.str.contains(s17.LAWREF).astype(int)
    P.drop(columns=["content"]).to_csv(INTERIM / "drafting_form.csv", index=False, encoding="utf-8")

    with (TAB / "coarse_validation_summary.txt").open("w", encoding="utf-8") as f:
        f.write("uptake rate by K, t (six consultations):\n")
        f.write(pd.Series({c: Cc[c].mean() for c in Cc.columns if c.startswith("up_k")}).round(4).to_string() + "\n\n")
        f.write(pd.crosstab(B["code"], B["group"] == "acad_org", margins=True)
                .rename(columns={True: "acad_org", False: "other_sample"}).to_string() + "\n\n")
        f.write(B[B["group"] == "acad_org"][["consultation_id", "article_id", "comment_row_id", "category", "uptake_count",
                                             "longest_span_words", "share_in_other_laws", "other_comments_sharing",
                                             "proposal_cue", "code"]].to_string(index=False) + "\n")
    print(open(TAB / "coarse_validation_summary.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
