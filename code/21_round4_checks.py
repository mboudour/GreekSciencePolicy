#!/usr/bin/env python3
"""Step 21: analyses added in the fourth revision (text and Table S2).

Direct tests of academic organizations against other organized actors and individual academics, placebo-adjusted
outcome, article x commenter-type cells, randomization inference (labels permuted within laws, 5,000 draws, seed
20261129), minister x government interactions, Cox model of time from submission to vote for all enacted laws.
Three comments are reassigned between academic bodies and academic unions after reading (see Section 4.3).

Inputs : data/interim/{comment_uptake, alignment_summary, all_laws_speed}.csv, data/raw/ministers/minister_tenures.csv
Output : outputs/tables/round4_summary.txt
"""
import importlib.util, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.stdout = open(ROOT / "outputs/tables/round4_summary.txt", "w", encoding="utf-8")
spec = importlib.util.spec_from_file_location("s16", ROOT / "code" / "16_tables_figures.py")
s16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s16)
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
from statsmodels.duration.hazard_regression import PHReg
W=str(ROOT / 'data/interim')+'/'
d=pd.read_csv(W+'comment_uptake.csv'); d=d[d.government!='Papandreou'].copy()
d.loc[d.comment_row_id.isin([211778,378984]),'category']='acad_institution'; d.loc[d.comment_row_id==292739,'category']='acad_union'
d['cid']=d.consultation_id.astype(str).astype(object); d['unit']=(d.cid+'_'+d.article_id.astype(str)).astype(object)
d['up']=d.uptake.astype(int); d['sci']=d.sci.astype(int); d['pl']=d.placebo.astype(float)
d['lw']=np.log1p(d.n_words); d['lown']=np.log1p(d.n_own); d['lnew']=np.log1p(d.n_new_in_article)
cats={'acad_org':['acad_institution','acad_union'],'acad_ind':['acad_individual'],'org_other':['other_organised'],'student':['student']}
for c,v in cats.items(): d[c]=d.category.isin(v).astype(int)
base='acad_org + acad_ind + org_other + student + lw + lown + lnew + sci'
fit=lambda f,x=d: smf.ols(f,x).fit(cov_type='cluster',cov_kwds={'groups':x['cid']})
def s(m,k='acad_org'): ci=m.conf_int().loc[k]; return f"{m.params[k]:.4f} [{ci[0]:.4f},{ci[1]:.4f}] p={m.pvalues[k]:.4f}"
m=fit(f'up ~ {base} + C(cid)'); print('main',s(m)); print('sci coef',s(m,'sci'))
t=m.t_test('acad_org - org_other = 0'); print('acad-other diff', float(np.ravel(t.effect)[0]), t.conf_int().round(4).tolist(), float(np.ravel(t.pvalue)[0]))
t2=m.t_test('acad_org - acad_ind = 0'); print('acad-acadind diff', float(np.ravel(t2.effect)[0]), t2.conf_int().round(4).tolist(), float(np.ravel(t2.pvalue)[0]))
d['adj']=d.up-d.pl; print('placebo-adjusted', s(fit(f'adj ~ {base} + C(cid)')))
print('placebo as outcome', s(fit(f'pl ~ {base} + C(cid)')))
# cell collapse: unit x category
g=d.groupby(['cid','unit','category']).agg(any_up=('up','max'),n=('up','size'),lw=('lw','mean'),lown=('lown','mean'),lnew=('lnew','first'),sci=('sci','first')).reset_index()
for c,v in cats.items(): g[c]=g.category.isin(v).astype(int)
g['cid']=g['cid'].astype(object); g['unit']=g['unit'].astype(object)
mc=smf.ols(f'any_up ~ acad_org + acad_ind + org_other + student + lw + lown + lnew + sci + np.log(n) + C(cid)',g).fit(cov_type='cluster',cov_kwds={'groups':g['cid']})
A=g[g.acad_org==1]; print('cells',len(g),'acad cells',len(A),'acad pos cells',A.any_up.sum(), s(mc))
# randomization inference: permute category labels within bills
X=['acad_org','acad_ind','org_other','student','lw','lown','lnew','sci']; gid=d['cid'].to_numpy()
keys,idx=np.unique(gid,return_inverse=True)
def within(M): 
    s_=np.zeros((len(keys),M.shape[1])); np.add.at(s_,idx,M); cnt=np.bincount(idx); return M-(s_/cnt[:,None])[idx]
y=within(d[['up']].astype(float).to_numpy())[:,0]
Z=within(d[['lw','lown','lnew','sci']].astype(float).to_numpy())
catv=d['category'].to_numpy()
def coef(cv):
    D=np.column_stack([np.isin(cv,v).astype(float) for v in cats.values()])
    Xm=np.column_stack([within(D),Z]); return np.linalg.lstsq(Xm,y,rcond=None)[0][0]
b0=coef(catv); rng=np.random.default_rng(20261129)
order=np.argsort(idx,kind='stable'); bounds=np.r_[0,np.cumsum(np.bincount(idx))]
perm=[]
for r in range(5000):
    cv=catv.copy()
    for k in range(len(keys)):
        seg=order[bounds[k]:bounds[k+1]]; cv[seg]=rng.permutation(catv[seg])
    perm.append(coef(cv))
perm=np.array(perm); p_ri=(np.sum(np.abs(perm)>=abs(b0))+1)/(len(perm)+1)
print('RI b0 %.4f p_two=%.4f p_one=%.4f perm sd %.4f'%(b0,p_ri,(np.sum(perm>=b0)+1)/(len(perm)+1),perm.std()))
# minister x government
Aal=pd.read_csv(W+'alignment_summary.csv'); Aal['d']=pd.to_datetime(Aal.cons_start); cm=s16.ministers(Aal)[['consultation_id','acad_min']]; d2=d.merge(cm,on='consultation_id',how='left')
d2['cid']=d2['cid'].astype(object)
d2['tsip']=(d2.government=='Tsipras').astype(int); d2['sam']=(d2.government=='Samaras').astype(int)
mm=fit('up ~ acad_org + acad_org:acad_min + acad_org:tsip + acad_org:sam + acad_ind + org_other + student + lw + lown + lnew + sci + C(cid)',d2)
print('acad_min interaction with gov interactions', s(mm,'acad_org:acad_min'))
mm0=fit('up ~ acad_org + acad_org:acad_min + acad_ind + org_other + student + lw + lown + lnew + sci + C(cid)',d2); print('acad_min interaction alone', s(mm0,'acad_org:acad_min'))
print('acad_min laws by gov', d2.drop_duplicates('cid').groupby(['government','acad_min']).size().to_dict())
# duration: Cox on enacted laws
L=pd.read_csv(W+'all_laws_speed.csv',parse_dates=['sub_date']); L=L[L.days_to_vote.notna()&(L.days_to_vote>=0)].copy()
L['G']=pd.cut(L.sub_date,pd.to_datetime(['2012-06-20','2015-01-26','2019-07-08','2030-01-01']),labels=['Samaras','Tsipras','Mitsotakis'],right=False)
L=L[L.G.notna()]; L['sam']=(L.G=='Samaras').astype(int); L['tsip']=(L.G=='Tsipras').astype(int); L['sci']=L.sci_title.astype(int)
L['dur']=L.days_to_vote+0.5
ph=PHReg(L['dur'],L[['sam','tsip','sci']]).fit()
hr=np.exp(ph.params); ci=np.exp(ph.conf_int()); 
print('Cox n',len(L)); 
for i,k in enumerate(['sam','tsip','sci']): print(k,'HR %.3f [%.3f,%.3f] p=%.4f'%(hr[i],ci[i,0],ci[i,1],ph.pvalues[i]))
print('median days by G', L.groupby('G').days_to_vote.median().to_dict(), 'max days', L.days_to_vote.max(), '>400', (L.days_to_vote>400).sum())
