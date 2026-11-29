#!/usr/bin/env python3
"""Step 17: validation requested by the reviewers.

A. Placebo with every possible draw: for each comment, overlap with EVERY other matched
   article of the same law (exact expected placebo rate), 1,000 simulated single draws
   (distribution), and a stricter placebo against the most similar other article.
B. Programmatic audit of positive matches: matched phrases, statutory quotation,
   shared source (same wording in other comments), proposal cues near the match,
   deletion requests. All 24 academic-organization positives + 300 other positives (seed 1).
C. Drafting form of every comment (proposal cues, article references, quotation marks)
   and the academic-organization estimate with these controls.

Inputs : data/processed/{article_outcomes_v2, comments, comments_classified, articles, comment_uptake}.parquet
Outputs: logs/validation_summary.txt                 (upload)
         data/interim/positives_audit.csv              (upload)
         data/interim/placebo_all_draws.csv
"""
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path("/Users/moses/WorkPlaces/Sharebox3/WorkingProjects/2. Projects/SocSci_Nets/GreekSciencePolicy")
PROC, INTERIM, LOGS = ROOT / "data/processed", ROOT / "data/interim", ROOT / "logs"
K, DF_MAX, MIN_SHARED = 5, 20, 2
rng = np.random.default_rng(1)
ACAD = {"acad_institution", "acad_union"}


def norm(s):
    s = re.sub(r"-\s*\n\s*", "", str(s or ""))
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("ς", "σ")
    return re.sub(r"[^0-9a-zα-ω]+", " ", s).strip()


def words(s):
    return norm(s).split()


def grams_w(w):
    return {" ".join(w[i:i + K]) for i in range(len(w) - K + 1)}


def spans(w, matched):
    """Maximal word spans of text w covered by matched 5-grams."""
    cover = np.zeros(len(w), bool)
    for i in range(len(w) - K + 1):
        if " ".join(w[i:i + K]) in matched:
            cover[i:i + K] = True
    out, i = [], 0
    while i < len(w):
        if cover[i]:
            j = i
            while j < len(w) and cover[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


# Greek cues (accent-free, ς→σ, as produced by norm)
PROPOSAL = re.compile(r"\b(?:προτειν\w*|προταση|προτασεισ|να προστεθ\w*|να αντικατασταθ\w*|να τροποποιηθ\w*|"
                      r"να συμπληρωθ\w*|να διατυπωθ\w*|να αναδιατυπωθ\w*|ωσ εξησ|να γινει|να οριστει|να προβλεφθ\w*)\b")
DELETE = re.compile(r"\b(?:να διαγραφ\w*|να απαλειφθ\w*|να αφαιρεθ\w*|να καταργηθ\w*|διαγραφη)\b")
ARTREF = re.compile(r"\b(?:αρθρ\w* \d+|παρ \d+|παραγραφ\w* \d+|εδαφ\w*|περιπτωσ\w* [α-ω0-9])\b")
LAWREF = re.compile(r"\b(?:ν \d{3,4}|νομου \d{3,4}|πδ \d+|π δ \d+)\b")


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    O = O[O["matched"] & ~O["coarse"] & (O["government"] != "Papandreou")].copy()
    U = pd.read_parquet(PROC / "comment_uptake.parquet")
    U = U[U["government"] != "Papandreou"]
    CM = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    U = U.merge(CM, on=["consultation_id", "article_id", "comment_row_id"], how="left")
    A = pd.read_parquet(PROC / "articles.parquet", columns=["consultation_id", "body_text"])

    # same construction as script 13
    O["w_final"] = O["law_body"].map(words)
    O["g_final"] = O["w_final"].map(grams_w)
    df = Counter(g for s in O["g_final"] for g in s)
    generic = {g for g, c in df.items() if c > DF_MAX}
    draft_vocab = {cid: set().union(*[grams_w(words(b)) for b in g["body_text"].fillna("")])
                   for cid, g in A[A["consultation_id"].isin(O["consultation_id"])].groupby("consultation_id")}
    O["g_new"] = [(gf - draft_vocab.get(c, set())) - generic for gf, c in zip(O["g_final"], O["consultation_id"])]
    key = list(zip(O["consultation_id"], O["article_id"]))
    new_by = dict(zip(key, O["g_new"]))
    fin_by = dict(zip(key, O["g_final"]))
    wfin_by = dict(zip(key, O["w_final"]))
    body_by = dict(zip(key, O["law_body"]))
    others = {c: list(g["article_id"]) for c, g in O.groupby("consultation_id")}
    # which law(s) each final 5-gram occurs in (statutory quotation check)
    law_of = defaultdict(set)
    for c, gs in zip(O["consultation_id"], O["g_final"]):
        for g in gs:
            law_of[g].add(c)

    # most similar other article of the same law (word-set Jaccard of final texts)
    wset = {k: set(v) for k, v in wfin_by.items()}
    nearest = {}
    for c, arts in others.items():
        for a in arts:
            best, bs = None, -1.0
            for b in arts:
                if b == a:
                    continue
                s1, s2 = wset[(c, a)], wset[(c, b)]
                j = len(s1 & s2) / max(1, len(s1 | s2))
                if j > bs:
                    best, bs = b, j
            nearest[(c, a)] = best

    # own new 5-grams per comment; placebo against every other article
    U["w_comm"] = U["content"].map(words)
    own_l, p_all, p_near, ncand = [], [], [], []
    for r in U.itertuples():
        own = (grams_w(r.w_comm) - draft_vocab.get(r.consultation_id, set())) - generic
        own_l.append(own)
        pool = [a for a in others[r.consultation_id] if a != r.article_id]
        hits = [len(own & new_by[(r.consultation_id, b)]) >= MIN_SHARED for b in pool]
        p_all.append(np.mean(hits) if hits else np.nan)
        ncand.append(len(pool))
        nb = nearest.get((r.consultation_id, r.article_id))
        p_near.append(float(len(own & new_by[(r.consultation_id, nb)]) >= MIN_SHARED) if nb is not None else np.nan)
    U["own"] = own_l
    U["p_all"], U["p_near"], U["n_pool"] = p_all, p_near, ncand
    U["grp"] = np.where(U["category"].isin(ACAD), "acad_org", U["category"])

    # 1,000 simulated single draws (each comment's draw hits with probability p_all)
    P = U["p_all"].fillna(0).to_numpy()
    sims = (rng.random((1000, len(P))) < P).mean(axis=1)
    pd.DataFrame({"draw": range(1000), "placebo_rate": sims}).to_csv(INTERIM / "placebo_all_draws.csv", index=False)

    # ---------- B. audit of positives ----------
    pos = U[U["uptake"]].copy()
    sel = pd.concat([pos[pos["grp"] == "acad_org"],
                     pos[pos["grp"] != "acad_org"].sample(n=min(300, (pos["grp"] != "acad_org").sum()), random_state=1)])
    # wording shared with other comments on the same law (coordinated / common source)
    by_law = defaultdict(list)
    for r in U.itertuples():
        by_law[r.consultation_id].append((r.comment_row_id, r.own))
    rows = []
    for r in sel.itertuples():
        k = (r.consultation_id, r.article_id)
        matched = r.own & new_by[k]
        sp_c = spans(r.w_comm, matched)
        sp_f = spans(wfin_by[k], matched)
        phr = [" ".join(r.w_comm[i:j]) for i, j in sp_c]
        longest = max((j - i for i, j in sp_c), default=0)
        other_law = np.mean([len(law_of[g] - {r.consultation_id}) > 0 for g in matched]) if matched else 0.0
        shared = sum(1 for cid, own in by_law[r.consultation_id] if cid != r.comment_row_id and len(own & matched) >= MIN_SHARED)
        # cues within 40 words before a matched span in the comment
        ctx = " ".join(" ".join(r.w_comm[max(0, i - 40):i]) for i, j in sp_c)
        whole = " ".join(r.w_comm)
        prop = bool(PROPOSAL.search(ctx)) or bool(PROPOSAL.search(whole[:300]))
        dele = bool(DELETE.search(ctx))
        lawref = bool(LAWREF.search(ctx))
        if dele:
            code = "contrary_or_deletion_request"
        elif other_law >= 0.5 or lawref:
            code = "statutory_quotation"
        elif shared >= 2:
            code = "shared_wording"
        elif prop and longest >= 8:
            code = "proposal_adopted"
        elif longest >= 8:
            code = "substantial_reuse_no_cue"
        else:
            code = "short_overlap"
        fin_ctx = " … ".join(" ".join(wfin_by[k][max(0, i - 15):j + 15]) for i, j in sp_f[:3])
        rows.append({"group": r.grp, "category": r.category, "consultation_id": r.consultation_id,
                     "article_id": r.article_id, "comment_row_id": r.comment_row_id, "government": r.government,
                     "uptake_count": r.uptake_count, "n_spans": len(sp_c), "longest_span_words": longest,
                     "share_in_other_laws": round(other_law, 3), "other_comments_sharing": shared,
                     "proposal_cue": prop, "deletion_cue": dele, "law_reference": lawref, "code": code,
                     "matched_phrases": " | ".join(phr), "final_context": fin_ctx,
                     "comment_excerpt": str(r.content)[:600].replace("\n", " ")})
    B = pd.DataFrame(rows)
    B.to_csv(INTERIM / "positives_audit.csv", index=False, encoding="utf-8")

    # ---------- C. drafting form and the academic estimate ----------
    U["whole"] = U["w_comm"].map(" ".join)
    U["f_prop"] = U["whole"].str.contains(PROPOSAL).astype(int)
    U["f_artref"] = U["whole"].str.contains(ARTREF).astype(int)
    U["f_quote"] = U["content"].fillna("").str.contains(r"[«\"“]").astype(int)
    U["f_lawref"] = U["whole"].str.contains(LAWREF).astype(int)
    U["up"] = U["uptake"].astype(int)
    U["cid"] = U["consultation_id"].astype(str)
    for c, v in [("acad_org", ACAD), ("acad_ind", {"acad_individual"}), ("org_other", {"other_organised"}),
                 ("student", {"student"})]:
        U[c] = U["category"].isin(v).astype(int)
    U["lw"], U["lown"], U["lnew"] = np.log1p(U["n_words"]), np.log1p(U["n_own"]), np.log1p(U["n_new_in_article"])
    U["sci"] = U["sci"].astype(int)
    D = U[["up", "cid", "acad_org", "acad_ind", "org_other", "student", "lw", "lown", "lnew", "sci",
           "f_prop", "f_artref", "f_quote", "f_lawref"]].copy()
    D["cid"] = D["cid"].astype(object)
    base = "up ~ acad_org + acad_ind + org_other + student + lw + lown + lnew + sci + C(cid)"
    fits = {}
    for lab, f in [("main", base), ("with drafting form", base + " + f_prop + f_artref + f_quote + f_lawref")]:
        m = smf.ols(f, D).fit(cov_type="cluster", cov_kwds={"groups": D["cid"]})
        fits[lab] = m
    mf = fits["with drafting form"]

    # ---------- summary ----------
    with (LOGS / "validation_summary.txt").open("w", encoding="utf-8") as fh:
        w = fh.write
        w(f"comments: {len(U)}; observed uptake rate {U['uptake'].mean():.4f}\n\n")
        w("A. PLACEBO\n")
        w(f"expected rate over all other articles: {U['p_all'].mean():.5f}\n")
        w(f"1,000 single draws: mean {sims.mean():.5f}, 2.5-97.5% [{np.quantile(sims, .025):.5f}, {np.quantile(sims, .975):.5f}]\n")
        w(f"most similar other article: {U['p_near'].mean():.5f}\n")
        w(f"comments with no other article in law: {(U['n_pool'] == 0).sum()}\n\n")
        g = U.groupby("grp").agg(n=("up", "size"), observed=("uptake", "mean"), placebo_all=("p_all", "mean"),
                                 placebo_nearest=("p_near", "mean"))
        w(g.round(5).to_string() + "\n\n")
        w("B. AUDIT OF POSITIVES (codes assigned in this order: deletion request, statutory quotation, "
          "shared wording, proposal adopted, substantial reuse without cue, short overlap)\n")
        w(pd.crosstab(B["code"], B["group"] == "acad_org", margins=True).rename(
            columns={True: "acad_org", False: "other_sample"}).to_string() + "\n\n")
        w("academic-organization positives:\n")
        w(B[B["group"] == "acad_org"][["consultation_id", "article_id", "category", "uptake_count", "longest_span_words",
                                       "share_in_other_laws", "other_comments_sharing", "proposal_cue", "code"]].to_string(index=False) + "\n\n")
        w(f"median longest span (words): acad_org {B[B.group=='acad_org'].longest_span_words.median()}, "
          f"other {B[B.group!='acad_org'].longest_span_words.median()}\n\n")
        w("C. DRAFTING FORM (share of comments)\n")
        w(U.groupby("grp")[["f_prop", "f_artref", "f_quote", "f_lawref"]].mean().round(3).to_string() + "\n\n")
        for lab, m in fits.items():
            ci = m.conf_int().loc["acad_org"]
            w(f"acad_org, bill FE, {lab}: {m.params['acad_org']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={m.pvalues['acad_org']:.4f}\n")
        for t in ["f_prop", "f_artref", "f_quote", "f_lawref"]:
            ci = mf.conf_int().loc[t]
            w(f"  {t}: {mf.params[t]:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={mf.pvalues[t]:.4f}\n")
    print(open(LOGS / "validation_summary.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
