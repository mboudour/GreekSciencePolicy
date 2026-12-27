#!/usr/bin/env python3
"""Step 23: analyses of the fifth revision, from public CSVs only.

Reads data/interim/{comment_uptake, article_outcomes_v2, all_laws_speed, round5_*}.csv
Writes outputs/tables/round5_summary.txt
"""
from pathlib import Path
import warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
W, OUT = ROOT / "data/interim", ROOT / "outputs/tables"
MANUAL = {211778: "acad_institution", 378984: "acad_institution", 292739: "acad_union"}
L = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)

d = pd.read_csv(W / "comment_uptake.csv")
d = d[d.government != "Papandreou"].copy()
d["category"] = [MANUAL.get(i, c) for i, c in zip(d.comment_row_id, d.category)]
r5 = pd.read_csv(W / "round5_comment_checks.csv")[["consultation_id", "article_id", "comment_row_id", "cat_full", "exact_grp", "near_grp", "uptake_count2"]]
d = d.merge(r5, on=["consultation_id", "article_id", "comment_row_id"], how="left")
d["cid"] = d.consultation_id.astype(str).astype(object)
d["aid"] = (d.consultation_id.astype(str) + "_" + d.article_id.astype(str)).astype(object)
d["up"] = d.uptake.astype(int); d["sci"] = d.sci.astype(int)
d["lw"], d["lown"], d["lnew"] = np.log1p(d.n_words), np.log1p(d.n_own), np.log1p(d.n_new_in_article)
CTRL = "lw + lown + lnew + sci"

def dummies(x, col):
    x = x.copy()
    x["acad_org"] = x[col].isin(["acad_institution", "acad_union"]).astype(int)
    for k, v in [("acad_ind", "acad_individual"), ("org_other", "other_organised"), ("student", "student")]:
        x[k] = (x[col] == v).astype(int)
    return x

def fit(x, fe="cid", ctrl=CTRL, col="category"):
    x = dummies(x, col)
    if fe == "aid":  # within-article transformation, same estimator as article dummies
        v = ["up", "acad_org", "acad_ind", "org_other", "student"] + [c.strip() for c in ctrl.split("+") if c.strip() != "sci"]
        z = x[v].sub(x.groupby("aid")[v].transform("mean")); z["cid"] = x.cid.values
        m = smf.ols("up ~ 0 + " + " + ".join(v[1:]), z).fit(cov_type="cluster", cov_kwds={"groups": z.cid})
        ci = m.conf_int().loc["acad_org"]
        return f"{m.params.acad_org:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={m.pvalues.acad_org:.4f} n={int(m.nobs)} acad={x.acad_org.sum()} acad_pos={x.loc[x.acad_org == 1, 'up'].sum()}"
    m = smf.ols(f"up ~ acad_org + acad_ind + org_other + student + {ctrl} + C({fe})", x).fit(cov_type="cluster", cov_kwds={"groups": x.cid})
    ci = m.conf_int().loc["acad_org"]
    return f"{m.params.acad_org:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={m.pvalues.acad_org:.4f} n={int(m.nobs)} acad={x.acad_org.sum()} acad_pos={x.loc[x.acad_org == 1, 'up'].sum()}"

p("== Main (window rule):", fit(d))
p("   article FE:", fit(d, fe="aid"))
p("   bill FE without new-n-gram control:", fit(d, ctrl="lw + lown + sci"))
p("== Commenter type from full text:", fit(d, col="cat_full"))
p("   article FE:", fit(d, fe="aid", col="cat_full"))
AO = ["acad_institution", "acad_union"]
agree = d[d.category.isin(AO) == d.cat_full.isin(AO)]
p("   comments where both rules agree on academic organization:", fit(agree))
p("   agreement overall %.3f; academic organization: window %d, full text %d, both %d" % (
    (d.category == d.cat_full).mean(), d.category.isin(["acad_institution", "acad_union"]).sum(),
    d.cat_full.isin(["acad_institution", "acad_union"]).sum(),
    (d.category.isin(["acad_institution", "acad_union"]) & d.cat_full.isin(["acad_institution", "acad_union"])).sum()))
p(pd.crosstab(d.category, d.cat_full).to_string())

p("== Duplicates")
e1 = d.drop_duplicates(["aid", "exact_grp"]); e2 = d.drop_duplicates(["aid", "near_grp"])
p("   exact duplicates removed within article:", fit(e1))
p("   near duplicates removed within article:", fit(e2))
g = d.sort_values("comment_row_id").groupby("near_grp")
s = g.first(); s["up"] = g.up.max(); s["n_words"] = g.n_words.max()
s["lw"] = np.log1p(s.n_words); s["n_rows"] = g.size()
s = s.reset_index(); s["cid"] = s.cid.astype(object)
p("   one observation per submission (near-duplicate group within consultation, any match):", fit(s, ctrl="lw + lown + lnew + sci"))
ao = d[d.category.isin(["acad_institution", "acad_union"])]
p("   academic organization: comments %d, distinct submissions %d, positive comments %d, distinct positive submissions %d, laws %d" % (
    len(ao), ao.near_grp.nunique(), ao.up.sum(), ao[ao.up == 1].near_grp.nunique(), ao[ao.up == 1].consultation_id.nunique()))
p("   all comments: %d, exact groups %d, near groups %d" % (len(d), d.groupby(["consultation_id", "exact_grp"]).ngroups, d.near_grp.nunique()))
p("== Gazette cleaning: uptake outcomes changed:", int(((d.uptake_count >= 2) != (d.uptake_count2 >= 2)).sum()))
lc = pd.read_csv(W / "round5_law_checks.csv")
p("   laws %d; article counts unchanged in %d; own heading found in %d, before Article 1 in all of them: %s; one law heading per text where found: %s" % (
    len(lc), (lc.n_old == lc.n_new).sum(), (lc.own_heading_pos >= 0).sum(),
    bool((lc.loc[lc.own_heading_pos >= 0, "own_heading_pos"] < lc.loc[lc.own_heading_pos >= 0, "first_art1_pos"]).all()),
    bool((lc.loc[lc.own_heading_pos >= 0, "n_law_headings"] == 1).all())))

p("== Science flag against draft body")
ac = pd.read_csv(W / "round5_article_checks.csv")
ac = ac.merge(pd.read_csv(W / "article_outcomes_v2.csv")[["consultation_id", "article_id", "government"]], on=["consultation_id", "article_id"])
ac = ac[ac.government != "Papandreou"]
for k in [1, 3]:
    p(f"   body hits >= {k}: flagged {(ac[ac.sci].body_sci_hits >= k).mean():.3f}, unflagged {(ac[~ac.sci].body_sci_hits >= k).mean():.3f}")
p("   articles flagged %d of %d" % (ac.sci.sum(), len(ac)))

p("== Article change, matched articles only")
O = pd.read_csv(W / "article_outcomes_v2.csv"); O = O[(O.government != "Papandreou") & ~O.coarse].copy()
O = O.merge(ac[["consultation_id", "article_id", "change2"]], on=["consultation_id", "article_id"], how="left")
O["cid"] = O.consultation_id.astype(str).astype(object); O["lc"] = np.log1p(O.n_comments); O["lenz"] = np.log1p(O.body_len); O["sci"] = O.sci.astype(int)
O["G"] = pd.Categorical(O.government, ["Mitsotakis", "Samaras", "Tsipras"])
M = O[O.matched]
for y in ["change", "change2"]:
    m1 = smf.ols(f"{y} ~ lc + sci + lenz + C(cid)", M).fit(cov_type="cluster", cov_kwds={"groups": M.cid})
    m2 = smf.ols(f"{y} ~ lc*G + sci*G + lenz + C(cid)", M).fit(cov_type="cluster", cov_kwds={"groups": M.cid})
    ci = m1.conf_int().loc["lc"]; c2 = m2.conf_int().loc["lc"]
    p(f"   {y}: n={int(m1.nobs)} log comments {m1.params.lc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; sci {m1.params.sci:.4f} [{m1.conf_int().loc['sci'][0]:.4f}, {m1.conf_int().loc['sci'][1]:.4f}]"
      f" | Mitsotakis {m2.params.lc:.4f} [{c2[0]:.4f}, {c2[1]:.4f}], x Tsipras {m2.params['lc:G[T.Tsipras]']:.4f} p={m2.pvalues['lc:G[T.Tsipras]']:.3f}, x Samaras {m2.params['lc:G[T.Samaras]']:.4f} p={m2.pvalues['lc:G[T.Samaras]']:.3f}")
p("   unmatched draft articles %d (not included)" % (~O.matched).sum())

p("== Days from submission to vote, enacted laws")
S = pd.read_csv(W / "all_laws_speed.csv", parse_dates=["sub_date"]); S = S[S.days_to_vote.notna() & (S.days_to_vote >= 0)].copy()
S["G"] = pd.cut(S.sub_date, pd.to_datetime(["2012-06-20", "2015-01-26", "2019-07-08", "2030-01-01"]), labels=["Samaras", "Tsipras", "Mitsotakis"], right=False)
S = S[S.G.notna()]
p(S.groupby("G").days_to_vote.describe()[["count", "25%", "50%", "75%"]].to_string())
p("   Kruskal-Wallis across governments:", stats.kruskal(*[x.days_to_vote for _, x in S.groupby("G")]))
p("   science/HE titles median %.1f vs other %.1f; Mann-Whitney p=%.3f" % (S[S.sci_title].days_to_vote.median(), S[~S.sci_title].days_to_vote.median(),
  stats.mannwhitneyu(S[S.sci_title].days_to_vote, S[~S.sci_title].days_to_vote).pvalue))
for gname, x in S.groupby("G"):
    a, b = x[x.sci_title].days_to_vote, x[~x.sci_title].days_to_vote
    p(f"   {gname}: science/HE median {a.median()} (n={len(a)}) vs other {b.median()}; p={stats.mannwhitneyu(a, b).pvalue:.3f}")
S["sam"] = (S.G == "Samaras").astype(int); S["tsip"] = (S.G == "Tsipras").astype(int); S["sci"] = S.sci_title.astype(int)
ph = PHReg(S.days_to_vote + 0.5, S[["sam", "tsip", "sci"]]).fit()
sr = ph.schoenfeld_residuals; ok = ~np.isnan(sr).any(1); rk = stats.rankdata((S.days_to_vote + 0.5).values[ok])
p("   Cox proportional-hazards check (Schoenfeld residuals vs rank of time):",
  "; ".join(f"{k} rho={stats.pearsonr(rk, sr[ok, i])[0]:.3f} p={stats.pearsonr(rk, sr[ok, i])[1]:.4f}" for i, k in enumerate(["Samaras", "Tsipras", "sci"])))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "round5_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")

# minister interaction for article change, matched articles, cleaned texts (Table S4)
import importlib.util
spec = importlib.util.spec_from_file_location("s16", ROOT / "code/16_tables_figures.py"); s16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s16)
cons = M.groupby("consultation_id").agg(ministry_code=("ministry_code", "first"), d=("cons_start", "first")).reset_index()
cons["d"] = pd.to_datetime(cons.d)
M4 = M.merge(s16.ministers(cons), on="consultation_id"); M4 = M4[M4.acad_min.notna()].copy(); M4["acad_min"] = M4.acad_min.astype(int)
m3 = smf.ols("change2 ~ lc*acad_min + sci + lenz + C(cid)", M4).fit(cov_type="cluster", cov_kwds={"groups": M4.cid})
for k in ["lc", "lc:acad_min"]:
    ci = m3.conf_int().loc[k]; p(f"== S4 article change (matched, cleaned) {k}: {m3.params[k]:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] p={m3.pvalues[k]:.3f} n={int(m3.nobs)}")
(OUT / "round5_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
