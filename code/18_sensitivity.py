#!/usr/bin/env python3
"""Step 18: sensitivity analyses reported in the text and in Table S2.

Support counts, specifications with and without controls, article fixed effects, academic bodies and unions
separately, science/HE subset, logit average marginal effects, government-specific estimates, feature-based
aggregation of comments, leave-one-law-out, deletion model, retention by commenter type, and wild cluster
bootstrap tests (restricted Rademacher, restricted six-point, unrestricted; 9,999 replications, seed 20261129).

Inputs : data/interim/{comment_uptake, bill_text_quality, article_outcomes_v2}.csv
Output : outputs/tables/sensitivity_summary.txt
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tables/sensitivity_summary.txt"
sys.stdout = open(OUT, "w", encoding="utf-8")
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
W=str(ROOT / 'data/interim')+'/'
d=pd.read_csv(W+'comment_uptake.csv'); d=d[d.government!='Papandreou'].copy()
q=pd.read_csv(W+'bill_text_quality.csv')[['consultation_id','fidelity_low_change']]; d=d.merge(q,on='consultation_id',how='left')
d['cid']=d.consultation_id.astype(str).astype(object); d['art']=(d.cid+'_'+d.article_id.astype(str)).astype(object)
d['up']=d.uptake.astype(int); d['sci']=d.sci.astype(int); d['placebo']=d.placebo.astype(float)
d['lw']=np.log1p(d.n_words); d['lown']=np.log1p(d.n_own); d['lnew']=np.log1p(d.n_new_in_article)
d['acad_org']=d.category.isin(['acad_institution','acad_union']).astype(int)
d['acad_inst']=(d.category=='acad_institution').astype(int); d['acad_union']=(d.category=='acad_union').astype(int)
d['acad_ind']=(d.category=='acad_individual').astype(int); d['org_other']=(d.category=='other_organised').astype(int); d['student']=(d.category=='student').astype(int)
d['G']=pd.Categorical(d.government,['Mitsotakis','Samaras','Tsipras']); d['ministry_code']=d.ministry_code.astype(object)
P=print
A=d[d.acad_org==1]
P('N',len(d),'pos',d.up.sum(),'placebo',d.placebo.sum(), 'rate %.4f'%d.up.mean(),'pl %.5f'%d.placebo.mean())
P('ACAD n',len(A),'inst',d.acad_inst.sum(),'union',d.acad_union.sum(),'pos',A.up.sum(),'inst pos',d[d.acad_inst==1].up.sum(),'articles',A.art.nunique(),'bills',A.cid.nunique(),'pos arts',A[A.up==1].art.nunique(),'pos bills',A[A.up==1].cid.nunique())
P('pos per bill',A[A.up==1].groupby('cid').size().to_dict())
P('rates', d.groupby('category').up.mean().round(4).to_dict(), 'acad %.4f'%A.up.mean())
P('placebo single draw by grp', d.assign(g=np.where(d.acad_org==1,'acad_org',d.category)).groupby('g').agg(n=('up','size'),up=('up','sum'),pl=('placebo','sum')).to_dict())
def fit(f,data=d,logit=False):
    if logit: 
        data=data[data.groupby('ministry_code')['up'].transform('max')>0]
        return smf.logit(f,data).fit(cov_type='cluster',cov_kwds={'groups':data['cid']},disp=0,maxiter=300)
    return smf.ols(f,data).fit(cov_type='cluster',cov_kwds={'groups':data['cid']})
def s(m,k): ci=m.conf_int().loc[k]; return f"{m.params[k]:.4f} [{ci[0]:.4f},{ci[1]:.4f}] p={m.pvalues[k]:.4f}"
base='acad_org + acad_ind + org_other + student + lw + lown'
P('main          ', s(fit(f'up ~ {base} + lnew + sci + C(cid)'),'acad_org'))
P('no lnew       ', s(fit(f'up ~ {base} + sci + C(cid)'),'acad_org'))
P('no controls   ', s(fit('up ~ acad_org + acad_ind + org_other + student + C(cid)'),'acad_org'))
P('art FE        ', s(fit(f'up ~ {base} + C(art)'),'acad_org'))
m=fit('up ~ acad_inst + acad_union + acad_ind + org_other + student + lw + lown + lnew + sci + C(cid)')
P('inst', s(m,'acad_inst'),' union', s(m,'acad_union'))
S=d[d.sci==1]; NS=d[d.sci==0]
P('SCI n',len(S),'bills',S.cid.nunique(),'acad',S.acad_org.sum(),'pos',S[S.acad_org==1].up.sum(),'raw acad %.4f ind %.4f'%(S[S.acad_org==1].up.mean(),S[S.category=='individual'].up.mean()))
P('SCI  ', s(fit(f'up ~ {base} + lnew + C(cid)',S),'acad_org'))
P('NSCI ', s(fit(f'up ~ {base} + lnew + C(cid)',NS),'acad_org'),'n',len(NS),'acad',NS.acad_org.sum(),'pos',NS[NS.acad_org==1].up.sum())
P('inter', s(fit('up ~ acad_org*sci + acad_ind + org_other + student + lw + lown + lnew + C(cid)'),'acad_org:sci'))
ml=fit(f'up ~ {base} + lnew + sci + C(G) + C(ministry_code) + fidelity_low_change',logit=True)
sm=ml.get_margeff(at='overall').summary_frame()
P('AME'); P(sm.loc[['acad_org','C(G)[T.Samaras]','C(G)[T.Tsipras]']].round(4).to_string())
P('OR', np.exp(ml.params['acad_org']).round(2), np.exp(ml.conf_int().loc['acad_org']).round(2).tolist(), 'logit n', ml.nobs)
for gov in ['Samaras','Tsipras','Mitsotakis']:
    g=d[d.government==gov]; mm=fit(f'up ~ {base} + lnew + sci + C(cid)',g)
    P(gov,'n',len(g),'acad',g.acad_org.sum(),'pos',g[g.acad_org==1].up.sum(), s(mm,'acad_org'))
dd=d.drop_duplicates(['consultation_id','article_id','category','n_words','n_own']).copy()
P('dedup n',len(dd),'removed',len(d)-len(dd),'acad',dd.acad_org.sum(),'pos',dd[dd.acad_org==1].up.sum())
P('dedup bill', s(fit(f'up ~ {base} + lnew + sci + C(cid)',dd),'acad_org'),' art', s(fit(f'up ~ {base} + C(art)',dd),'acad_org'))
vals=[]
for b in A.cid.unique():
    mm=fit(f'up ~ {base} + lnew + sci + C(cid)',d[d.cid!=b]); vals.append((b,mm.params['acad_org'],mm.pvalues['acad_org']))
v=pd.DataFrame(vals,columns=['b','e','p']).sort_values('p'); P('LOBO n',len(v),'min %.4f max %.4f maxp %.4f'%(v.e.min(),v.e.max(),v.p.max())); P(v.tail(4).to_string())
# deletion
a=pd.read_csv(W+'article_outcomes_v2.csv'); a=a[a.government!='Papandreou']; a['n_acad_org']=a.n_acad_institution+a.n_acad_union
b=a[~a.coarse].copy(); b['cid']=b.consultation_id.astype(str).astype(object); b['deleted']=b.deleted.astype(int)
for k,c in [('l_org','n_acad_org'),('l_ind','n_individual'),('l_oth','n_other_organised'),('l_ai','n_acad_individual'),('l_st','n_student')]: b[k]=np.log1p(b[c])
b['sci']=b.sci.astype(int); b['lbody']=np.log1p(b.body_len)
md=smf.ols('deleted ~ l_org+l_ai+l_oth+l_st+l_ind+sci+lbody+C(cid)',b).fit(cov_type='cluster',cov_kwds={'groups':b.cid})
P('deletion l_org', s(md,'l_org'), 'arts with acad',(b.n_acad_org>0).sum(),'deleted',b[b.n_acad_org>0].deleted.sum())
P('other del coefs', {k:round(md.pvalues[k],3) for k in ['l_ai','l_oth','l_st','l_ind']})
cats=['acad_institution','acad_union','acad_individual','student','other_organised','individual']
cuc=d.category.value_counts()
P(pd.DataFrame({'all':[a[f'n_{c}'].sum() for c in cats],'cu':[cuc.get(c,0) for c in cats]},index=cats).assign(r=lambda x:(x.cu/x['all']).round(3)).to_string())
P('acad org by gov x status', a.assign(st=np.where(a.coarse,'coarse',np.where(a.deleted==1,'del','m'))).groupby(['government','st']).n_acad_org.sum().to_dict())

# ---------- wild cluster bootstrap ----------
d=pd.read_csv(W+'comment_uptake.csv'); d=d[d.government!='Papandreou'].copy()
d['up']=d.uptake.astype(float); d['sci']=d.sci.astype(float)
d['lw']=np.log1p(d.n_words); d['lown']=np.log1p(d.n_own); d['lnew']=np.log1p(d.n_new_in_article)
for c,v in [('acad_org',['acad_institution','acad_union']),('acad_ind',['acad_individual']),('org_other',['other_organised']),('student',['student'])]: d[c]=d.category.isin(v).astype(float)
X=['acad_org','acad_ind','org_other','student','lw','lown','lnew','sci']; g=d.consultation_id.values
W=d[['up']+X]; Wd=W-W.groupby(g).transform('mean'); y=Wd.up.values; Xf=Wd[X].values; Xr=Xf[:,1:]
keys,idx=np.unique(g,return_inverse=True); G=len(keys); n=len(y); k=len(X)+G
XtXi=np.linalg.inv(Xf.T@Xf)
def t(yv):
    b=XtXi@(Xf.T@yv); e=yv-Xf@b; S=np.zeros((G,len(X))); np.add.at(S,idx,Xf*e[:,None]); V=XtXi@(S.T@S)@XtXi*G/(G-1)*(n-1)/(n-k); return b[0]/np.sqrt(V[0,0]),b[0]
t0,b0=t(y); br=np.linalg.lstsq(Xr,y,rcond=None)[0]; fr=Xr@br; er=y-fr
rng=np.random.default_rng(20261129); B=9999
ts=np.array([t(fr+er*rng.choice([-1.,1.],G)[idx])[0] for _ in range(B)])
print('WCR b=%.4f t=%.3f p=%.4f'%(b0,t0,(np.sum(np.abs(ts)>=abs(t0))+1)/(B+1)))
# unrestricted (WCU): bootstrap around the full-model fit, test t*-type centred at b0
bf=XtXi@(Xf.T@y); ff=Xf@bf; ef=y-ff
def tc(yv):
    b=XtXi@(Xf.T@yv); e=yv-Xf@b; S=np.zeros((G,len(X))); np.add.at(S,idx,Xf*e[:,None]); V=XtXi@(S.T@S)@XtXi*G/(G-1)*(n-1)/(n-k); return (b[0]-b0)/np.sqrt(V[0,0])
rng=np.random.default_rng(20261129)
tu=np.array([tc(ff+ef*rng.choice([-1.,1.],G)[idx]) for _ in range(B)])
print('WCU p=%.4f'%((np.sum(np.abs(tu)>=abs(t0))+1)/(B+1)))
# Webb six-point weights, restricted
wv=np.array([-np.sqrt(1.5),-1,-np.sqrt(.5),np.sqrt(.5),1,np.sqrt(1.5)])
rng=np.random.default_rng(20261129)
tw=np.array([t(fr+er*rng.choice(wv,G)[idx])[0] for _ in range(B)])
print('WCR-Webb p=%.4f'%((np.sum(np.abs(tw)>=abs(t0))+1)/(B+1)))
print('treated clusters (bills with acad comments):', len(np.unique(g[d.acad_org.values==1])))
