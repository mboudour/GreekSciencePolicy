#!/usr/bin/env python3
"""Step 16: reproduce every table and figure of the paper from the processed data.

Inputs (all produced by steps 02-15):
  data/processed/comment_uptake.parquet, article_outcomes_v2.parquet
  data/interim/uptake_robustness.csv, bill_text_quality.csv, bill_process.csv,
               all_laws_speed.csv, alignment_summary.csv, sci_consultation_summary.csv
  data/raw/ministers/minister_tenures.csv

Outputs:
  outputs/tables/table1_sample.csv ... table4_academic_ministers.csv, tableA1_article_change.csv
  outputs/tables/results_summary.md      (all tables in one file; upload)
  outputs/figures/fig2_robustness.png / .pdf
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC, INTERIM = ROOT / "data/processed", ROOT / "data/interim"
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
GOVS = ["Mitsotakis", "Samaras", "Tsipras"]
md = []


def coef_table(m, keys, name):
    ci = m.conf_int()
    t = pd.DataFrame({"model": name, "term": keys, "estimate": m.params[keys].values,
                      "ci_low": ci.loc[keys, 0].values, "ci_high": ci.loc[keys, 1].values,
                      "p": m.pvalues[keys].values, "n": int(m.nobs)})
    return t


def obj(df):
    """patsy cannot read pandas' new string dtype: convert string columns to object."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
    return df


def cluster(formula, data, logit=False):
    data = obj(data)
    if logit and "C(ministry_code)" in formula:
        # ministries without any positive outcome are perfectly predicted and make the Hessian singular
        data = data[data.groupby("ministry_code")["up"].transform("max") > 0]
    f = smf.logit if logit else smf.ols
    kw = dict(disp=0, maxiter=300) if logit else {}
    return f(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["cid"]}, **kw)


def save(df, fname, title):
    df.to_csv(TAB / fname, index=False)
    md.append(f"## {title}\n\n" + df.round(4).to_markdown(index=False) + "\n")


def ministers(cons):
    T = pd.read_csv(ROOT / "data/raw/ministers/minister_tenures.csv", parse_dates=["start", "end"])
    out = []
    for r in cons.itertuples():
        t = T[(T.ministry_code == r.ministry_code) & (T.start <= r.d) & (T.end > r.d)]
        out.append((r.consultation_id, t.minister.iloc[0] if len(t) else None,
                    t.academic.iloc[0] if len(t) else np.nan))
    return pd.DataFrame(out, columns=["consultation_id", "minister", "acad_min"])


def main():
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(INTERIM / "alignment_summary.csv")
    A = A[A.government != "Papandreou"].copy()
    A["d"] = pd.to_datetime(A.cons_start)
    Q = pd.read_csv(INTERIM / "bill_text_quality.csv")[["consultation_id", "fidelity_low_change"]]
    Mn = ministers(A)

    # comment-level data
    U = pd.read_parquet(PROC / "comment_uptake.parquet") if (PROC / "comment_uptake.parquet").exists() else pd.read_csv(INTERIM / "comment_uptake.csv")
    U = U[U.government.isin(GOVS)].merge(Q, on="consultation_id", how="left").merge(Mn, on="consultation_id", how="left")
    U["cid"] = U.consultation_id.astype(str)
    U["art"] = U.cid + "_" + U.article_id.astype(str)
    U["up"] = U.uptake.astype(int); U["sci"] = U.sci.astype(int)
    U["lw"], U["lown"], U["lnew"] = np.log1p(U.n_words), np.log1p(U.n_own), np.log1p(U.n_new_in_article)
    U["acad_org"] = U.category.isin(["acad_institution", "acad_union"]).astype(int)
    U["acad_ind"] = (U.category == "acad_individual").astype(int)
    U["acad_any"] = U.category.str.startswith("acad").astype(int)
    U["org_other"] = (U.category == "other_organised").astype(int)
    U["student"] = (U.category == "student").astype(int)
    U["G"] = pd.Categorical(U.government, GOVS)

    # article-level data
    O = (pd.read_parquet(PROC / "article_outcomes_v2.parquet").drop(columns=["cons_body", "law_body"])
         if (PROC / "article_outcomes_v2.parquet").exists() else pd.read_csv(INTERIM / "article_outcomes_v2.csv"))
    O = O[O.government.isin(GOVS)].merge(Mn, on="consultation_id", how="left")

    # Table 1: sample
    t1 = (O.groupby("government").agg(bills=("consultation_id", "nunique"), articles=("article_id", "size"),
                                       sci_articles=("sci", "sum"), comments=("n_comments", "sum"))
            .join(U.groupby("government").agg(comments_in_uptake=("up", "size"), uptake_rate=("up", "mean"),
                                              placebo_rate=("placebo", "mean")))
            .reindex(["Samaras", "Tsipras", "Mitsotakis"]).reset_index())
    save(t1, "table1_sample.csv", "Table 1. Sample by government (comments: all comments on verified bills)")

    # Table 2: uptake by commenter type
    X = "acad_org + acad_ind + org_other + student + lw + lown + lnew + sci"
    keys = ["acad_org", "acad_ind", "org_other", "student"]
    m1 = cluster(f"up ~ {X} + C(cid)", U)
    m2 = cluster("up ~ acad_org + acad_ind + org_other + student + lw + lown + C(art)", U)
    m3 = cluster(f"up ~ {X} + C(G) + C(ministry_code) + fidelity_low_change", U, logit=True)
    t2 = pd.concat([coef_table(m1, keys, "LPM, bill FE"), coef_table(m2, keys, "LPM, article FE"),
                    coef_table(m3, keys + ["C(G)[T.Samaras]", "C(G)[T.Tsipras]", "fidelity_low_change"],
                               "Logit, government + ministry FE")])
    save(t2, "table2_uptake.csv", "Table 2. Comment uptake by commenter type (reference: individuals)")

    # Figure 2 + robustness table
    R = pd.read_csv(INTERIM / "uptake_robustness.csv")
    R = R[R.government.isin(GOVS)].copy()
    R["cid"] = R.consultation_id.astype(str); R["sci"] = R.sci.astype(int)
    R["lw"], R["lown"], R["lnew"] = np.log1p(R.n_words), np.log1p(R.n_own), np.log1p(R.n_new_in_article)
    R["acad_org"] = R.category.isin(["acad_institution", "acad_union"]).astype(int)
    R["acad_ind"] = (R.category == "acad_individual").astype(int)
    R["org_other"] = (R.category == "other_organised").astype(int)
    rows = []
    for k in (4, 5, 6):
        for t in (1, 2, 3):
            m = cluster(f"up_k{k}_t{t} ~ acad_org + acad_ind + org_other + lw + lown + lnew + sci + C(cid)", R)
            ci = m.conf_int().loc["acad_org"]
            rows.append({"K": k, "threshold": t, "rate": R[f"up_k{k}_t{t}"].mean(), "acad_org": m.params["acad_org"],
                         "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues["acad_org"]})
    rb = pd.DataFrame(rows)
    save(rb, "tableA2_robustness.csv", "Table A2. Academic bodies' uptake advantage across n-gram length and threshold")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    lab = [f"K={r.K}, t={r.threshold}" for r in rb.itertuples()]
    y = np.arange(len(rb))[::-1]
    ax.errorbar(rb.acad_org, y, xerr=[rb.acad_org - rb.ci_low, rb.ci_high - rb.acad_org], fmt="o", color="black",
                ecolor="grey", capsize=2)
    ax.axvline(0, lw=0.8, color="grey", ls="--")
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8)
    ax.set_xlabel("Difference in uptake probability vs individuals (95% CI)")
    fig.tight_layout(); fig.savefig(FIG / "fig2_robustness.png", dpi=300); fig.savefig(FIG / "fig2_robustness.pdf")

    # Table 3: legislative process
    P = pd.read_csv(INTERIM / "bill_process.csv").merge(A[["consultation_id", "government", "ministry_code"]],
                                                         on="consultation_id")
    S = pd.read_csv(INTERIM / "sci_consultation_summary.csv")[["consultation_id", "sci_share"]]
    P = P.merge(S, on="consultation_id", how="left")
    P["G"] = pd.Categorical(P.government, GOVS)
    t3a = (P.groupby("government").agg(bills=("consultation_id", "size"), cons_days=("cons_days", "median"),
                                       share_under_14d=("cons_days", lambda x: (x < 14).mean()),
                                       gap_to_submission=("gap_to_submission", "median"),
                                       days_to_vote=("days_to_vote", "median"), report_posted=("has_report", "mean"))
             .reindex(["Samaras", "Tsipras", "Mitsotakis"]).reset_index())
    save(t3a, "table3a_process_medians.csv", "Table 3a. Legislative process of the verified bills (medians)")
    rows = []
    for y_, lab_ in [("cons_days", "consultation days"),
                     ("np.log1p(gap_to_submission.clip(lower=0))", "log gap to submission"),
                     ("np.log1p(days_to_vote)", "log days to vote")]:
        m = smf.ols(f"{y_} ~ sci_share + G + C(ministry_code)", obj(P)).fit(cov_type="HC1")
        rows.append(coef_table(m, ["sci_share", "G[T.Samaras]", "G[T.Tsipras]"], lab_))
    L = pd.read_csv(INTERIM / "all_laws_speed.csv", parse_dates=["sub_date"])
    L = L[L.days_to_vote.between(0, 400)].copy()
    L["G"] = pd.cut(L.sub_date, pd.to_datetime(["2012-06-20", "2015-01-26", "2019-07-08", "2030-01-01"]),
                    labels=["Samaras", "Tsipras", "Mitsotakis"], right=False)
    L = L[L.G.notna()]; L["G"] = pd.Categorical(L.G.astype(str), GOVS); L["sci"] = L.sci_title.astype(int)
    m = smf.ols("np.log1p(days_to_vote) ~ sci*G", obj(L)).fit(cov_type="HC1")
    rows.append(coef_table(m, [k for k in m.params.index if k != "Intercept"], "all laws: log days to vote"))
    save(pd.concat(rows), "table3b_process_models.csv", "Table 3b. Process models")

    # Table 4: academic ministers
    U4 = U[U.acad_min.notna()]
    m1 = cluster("up ~ acad_org*acad_min + acad_any + lw + lown + lnew + sci + C(cid)", U4)
    m2 = cluster("up ~ acad_min + C(G) + C(ministry_code) + acad_org + acad_any + lw + lown + lnew + sci", U4, logit=True)
    O4 = O[~O.coarse & O.matched & O.acad_min.notna() & O.change.notna()].copy()
    O4["cid"] = O4.consultation_id.astype(str); O4["lc"] = np.log1p(O4.n_comments)
    O4["lenz"] = np.log1p(O4.body_len); O4["sci"] = O4.sci.astype(int)
    m3 = cluster("change ~ lc*acad_min + sci + lenz + C(cid)", O4)
    t4 = pd.concat([coef_table(m1, ["acad_org", "acad_org:acad_min"], "uptake, bill FE"),
                    coef_table(m2, ["acad_min"], "uptake, logit, government + ministry FE"),
                    coef_table(m3, ["lc", "lc:acad_min"], "article change, bill FE")])
    save(t4, "table4_academic_ministers.csv",
         f"Table 4. Ministers with an academic background ({int(A.merge(Mn).acad_min.sum())} of {len(A)} bills)")

    # Table A1: article change
    O5 = O[~O.coarse & O.matched & O.change.notna()].copy()
    O5["cid"] = O5.consultation_id.astype(str); O5["lc"] = np.log1p(O5.n_comments)
    O5["lenz"] = np.log1p(O5.body_len); O5["sci"] = O5.sci.astype(int); O5["G"] = pd.Categorical(O5.government, GOVS)
    m = cluster("change ~ lc*G + sci*G + lenz + C(cid)", O5)
    save(coef_table(m, [k for k in m.params.index if k.startswith(("lc", "sci", "lenz"))], "article change, bill FE"),
         "tableA1_article_change.csv", "Table A1. Article change between draft and final law")

    (TAB / "results_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote tables to", TAB, "and figure to", FIG)


if __name__ == "__main__":
    main()
