#!/usr/bin/env python3
"""Step 19: bring the six consultations posted by part or chapter into the uptake analysis.

1. Split each posted part into its draft articles ("Άρθρο k", accepted only in sequence, so that
   references such as "άρθρο 5 του ν. ..." are ignored).
2. Align the draft articles to the articles of the final law (as in script 11: TF-IDF title and body
   similarity, optimal one-to-one assignment, minimum score 0.30).
3. Comments are attached to parts, not articles. For a comment on part P, the final text is the set of
   final-law articles matched to the draft articles of P; uptake is computed exactly as in script 13
   (own new 5-grams of the comment, minus the bill's draft vocabulary and boilerplate, shared with the
   new 5-grams of that final text, threshold 2). Placebo: another part of the same law (one draw, seed 1)
   and the expected rate over all other parts.
4. Pool with the article-level data (script 13) and re-estimate the academic-organization difference
   (bill FE, unit FE where the unit is the article or the part), leave-one-law-out, wild cluster bootstrap.

Outputs:
  data/interim/coarse_split_summary.csv     per consultation: parts, draft articles found, matched
  data/interim/comment_uptake_coarse.csv    comment-level outcomes for the six consultations (no texts)
  outputs/tables/coarse_summary.txt         (upload)
"""
import importlib.util
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM, TXT, TAB = ROOT / "data/processed", ROOT / "data/interim", ROOT / "data/raw/fek/txt", ROOT / "outputs/tables"
K, DF_MAX, MIN_SHARED, MIN_SCORE = 5, 20, 2, 0.30
rng = np.random.default_rng(1)


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s11 = load("s11", "11_align_articles.py")
s13 = load("s13", "13_comment_uptake.py")
grams, norm_g = s13.grams, s13.norm

HEAD = re.compile(r"(?:^|(?<=\s))Άρθρο\s+(\d{1,3})(?!\s*(?:του|της|των|παρ|ν\.|ν\s|π\.δ))")


def split_part(text, k_next):
    """Return list of (number, title, body) for draft articles in a part, accepting only k_next, k_next+1, ..."""
    text = str(text or "")
    pos = []
    for m in HEAD.finditer(text):
        n = int(m.group(1))
        # accept the next number, allowing small gaps where a heading was not recognized
        if k_next is None or k_next <= n <= k_next + 10:
            pos.append((m.start(), m.end(), n))
            k_next = n + 1
    arts = []
    for i, (s, e, n) in enumerate(pos):
        seg = text[e: pos[i + 1][0] if i + 1 < len(pos) else len(text)]
        m = re.search(r"\s1\.\s", seg)
        title = seg[: m.start()] if m and m.start() < 400 else seg[:200]
        arts.append((n, " ".join(title.split()), seg))
    return arts, k_next


def main():
    O = pd.read_parquet(PROC / "article_outcomes_v2.parquet")
    coarse_ids = sorted(O.loc[O["coarse"], "consultation_id"].unique())
    A = pd.read_parquet(PROC / "articles.parquet")
    M = pd.read_parquet(PROC / "comments.parquet")[["consultation_id", "article_id", "comment_row_id", "content"]]
    Mc = pd.read_parquet(PROC / "comments_classified.parquet")[["consultation_id", "article_id", "comment_row_id", "category", "n_words"]]
    L = O.drop_duplicates("consultation_id").set_index("consultation_id")

    # boilerplate exactly as in script 13 (final articles of matched, non-coarse units)
    Om = O[O["matched"] & ~O["coarse"]]
    df = Counter(g for b in Om["law_body"] for g in grams(b))
    generic = {g for g, c in df.items() if c > DF_MAX}

    summ, unit_new, unit_sci, rows = [], {}, {}, []
    for cid in coarse_ids:
        n, y = int(L.loc[cid, "law_no"]), int(L.loc[cid, "law_year"])
        law = s11.split_law((TXT / f"N_{n}_{y}.txt").read_text(encoding="utf-8"))
        parts = A[A["consultation_id"] == cid].sort_values("order")
        parts = parts[parts["body_text"].fillna("").str.len() > 50]
        sub, k_next = [], None
        for _, p in parts.iterrows():
            arts, k_next = split_part(p["body_text"], k_next)
            for num, t, b in arts:
                sub.append({"part_id": p["article_id"], "num": num, "title": t, "body": b})
        draft_vocab = set().union(*[grams(b) for b in parts["body_text"].fillna("")])
        if not sub or not law:
            summ.append({"consultation_id": cid, "law": f"{n}/{y}", "parts": len(parts), "draft_articles": len(sub),
                         "law_articles": len(law), "matched": 0})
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
            fin = set().union(*[grams(law[match[i]]["law_body"]) for i in idx]) if idx else set()
            if idx:  # parts whose articles could not be found or matched are left out, not counted as zero uptake
                unit_new[(cid, pid)] = (fin - draft_vocab) - generic
        for pid, s in zip(parts["article_id"], parts["sci"]):
            unit_sci[(cid, pid)] = bool(s)
        summ.append({"consultation_id": cid, "law": f"{n}/{y}", "parts": len(parts), "draft_articles": len(sub),
                     "law_articles": len(law), "matched": len(match),
                     "parts_used": sum((cid, q) in unit_new for q in parts["article_id"]),
                     "comments_on_parts": int(parts["n_comments"].sum()),
                     "comments_on_used_parts": int(parts.loc[[(cid, q) in unit_new for q in parts["article_id"]], "n_comments"].sum()),
                     "first_titles": " | ".join(x["title"][:50] for x in sub[:3])})
        # comments
        mc = M[M["consultation_id"] == cid].merge(Mc, on=["consultation_id", "article_id", "comment_row_id"], how="inner")
        pids = list(parts["article_id"])
        for r in mc.itertuples():
            if (cid, r.article_id) not in unit_new:
                continue
            own = (grams(r.content) - draft_vocab) - generic
            new = unit_new[(cid, r.article_id)]
            up = len(own & new)
            pool = [q for q in pids if q != r.article_id and unit_new.get((cid, q))]
            pl = len(own & unit_new[(cid, pool[rng.integers(len(pool))])]) if pool else np.nan
            pall = np.mean([len(own & unit_new[(cid, q)]) >= MIN_SHARED for q in pool]) if pool else np.nan
            rows.append({"consultation_id": cid, "article_id": r.article_id, "comment_row_id": r.comment_row_id,
                         "category": r.category, "n_words": r.n_words, "n_own": len(own), "n_new_in_article": len(new),
                         "uptake_count": up, "uptake": up >= MIN_SHARED, "placebo_count": pl,
                         "placebo": (pl >= MIN_SHARED) if pl == pl else np.nan, "placebo_all": pall,
                         "government": L.loc[cid, "government"], "ministry_code": L.loc[cid, "ministry_code"],
                         "sci": unit_sci[(cid, r.article_id)], "coarse": True})

    Sm, Cc = pd.DataFrame(summ), pd.DataFrame(rows)
    Sm.to_csv(INTERIM / "coarse_split_summary.csv", index=False, encoding="utf-8")
    Cc.to_csv(INTERIM / "comment_uptake_coarse.csv", index=False, encoding="utf-8")

    # ---------- pooled models ----------
    U = pd.read_csv(INTERIM / "comment_uptake.csv")
    U = U[U["government"] != "Papandreou"].assign(coarse=False)
    D = pd.concat([U, Cc], ignore_index=True)
    D["cid"] = D["consultation_id"].astype(str).astype(object)
    D["unit"] = (D["cid"] + "_" + D["article_id"].astype(str)).astype(object)
    D["up"] = D["uptake"].astype(int)
    D["sci"] = D["sci"].astype(int)
    D["lw"], D["lown"], D["lnew"] = np.log1p(D["n_words"]), np.log1p(D["n_own"]), np.log1p(D["n_new_in_article"])
    for c, v in [("acad_org", ["acad_institution", "acad_union"]), ("acad_ind", ["acad_individual"]),
                 ("org_other", ["other_organised"]), ("student", ["student"])]:
        D[c] = D["category"].isin(v).astype(int)
    base = "acad_org + acad_ind + org_other + student + lw + lown"

    def fit(f, d):
        return smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d["cid"]})

    def s(m, k="acad_org"):
        ci = m.conf_int().loc[k]
        return f"{m.params[k]:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={m.pvalues[k]:.4f}"

    out = []
    w = out.append
    w("COARSE SPLIT\n" + Sm.to_string(index=False) + "\n")
    w(f"coarse comments analysed: {len(Cc)}; uptake {Cc['uptake'].mean():.4f}; placebo {Cc['placebo'].mean():.4f}; "
      f"placebo over all parts {Cc['placebo_all'].mean():.4f}\n")
    w("coarse by category:\n" + Cc.groupby("category").agg(n=("uptake", "size"), up=("uptake", "sum")).to_string() + "\n")
    for lab, d in [("article-level only", D[~D["coarse"]]), ("pooled", D)]:
        A_ = d[d["acad_org"] == 1]
        w(f"\n[{lab}] n={len(d)} laws={d['cid'].nunique()} acad={len(A_)} acad_pos={A_['up'].sum()} "
          f"laws_with_acad={A_['cid'].nunique()} laws_with_acad_pos={A_.loc[A_['up'] == 1, 'cid'].nunique()} "
          f"rate acad={A_['up'].mean():.4f} ind={d.loc[d['category'] == 'individual', 'up'].mean():.4f}\n")
        w(f"  bill FE: {s(fit(f'up ~ {base} + lnew + sci + C(cid)', d))}\n")
        w(f"  unit FE: {s(fit(f'up ~ {base} + C(unit)', d))}\n")
    for gov in ["Samaras", "Tsipras", "Mitsotakis"]:
        g = D[D["government"] == gov]
        A_ = g[g["acad_org"] == 1]
        w(f"  pooled {gov}: n={len(g)} acad={len(A_)} pos={A_['up'].sum()} {s(fit(f'up ~ {base} + lnew + sci + C(cid)', g))}\n")
    S_ = D[D["sci"] == 1]
    w(f"  pooled sci/HE units: n={len(S_)} acad={S_['acad_org'].sum()} {s(fit(f'up ~ {base} + lnew + C(cid)', S_))}\n")
    w("  pooled acad positives by law: " + str(D[(D.acad_org == 1) & (D.up == 1)].groupby("cid").size().to_dict()) + "\n")
    vals = []
    for b in D.loc[D["acad_org"] == 1, "cid"].unique():
        m = fit(f"up ~ {base} + lnew + sci + C(cid)", D[D["cid"] != b])
        vals.append((m.params["acad_org"], m.pvalues["acad_org"]))
    v = np.array(vals)
    w(f"  pooled leave-one-law-out: min {v[:, 0].min():.4f} max {v[:, 0].max():.4f} max p {v[:, 1].max():.4f}\n")

    # wild cluster bootstrap, bill FE via within transformation
    X = ["acad_org", "acad_ind", "org_other", "student", "lw", "lown", "lnew", "sci"]
    gid = D["cid"].to_numpy()
    Wm = D[["up"] + X].astype(float)
    Wd = Wm - Wm.groupby(gid).transform("mean")
    y, Xf = Wd["up"].to_numpy(), Wd[X].to_numpy()
    keys, idx = np.unique(gid, return_inverse=True)
    G, n_, k_ = len(keys), len(y), len(X) + len(keys)
    XtXi = np.linalg.inv(Xf.T @ Xf)

    def tstat(yv, b_null=0.0):
        b = XtXi @ (Xf.T @ yv)
        e = yv - Xf @ b
        Sg = np.zeros((G, len(X)))
        np.add.at(Sg, idx, Xf * e[:, None])
        V = XtXi @ (Sg.T @ Sg) @ XtXi * G / (G - 1) * (n_ - 1) / (n_ - k_)
        return (b[0] - b_null) / np.sqrt(V[0, 0]), b[0]

    t0, b0 = tstat(y)
    br = np.linalg.lstsq(Xf[:, 1:], y, rcond=None)[0]
    fr, er = Xf[:, 1:] @ br, y - Xf[:, 1:] @ br
    B = 9999
    for lab, wts in [("Rademacher", np.array([-1.0, 1.0])),
                     ("six-point", np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)]))]:
        r_ = np.random.default_rng(20261129)
        ts = np.array([tstat(fr + er * r_.choice(wts, G)[idx])[0] for _ in range(B)])
        w(f"  pooled WCR {lab}: b={b0:.4f} t={t0:.3f} p={(np.sum(np.abs(ts) >= abs(t0)) + 1) / (B + 1):.4f}\n")
    (TAB / "coarse_summary.txt").write_text("".join(out), encoding="utf-8")
    print("".join(out))


if __name__ == "__main__":
    main()
