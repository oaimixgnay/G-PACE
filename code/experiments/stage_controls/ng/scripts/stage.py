import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from gpace.features import ProjectedInputs, interaction_design

def center(z,groups):
    frame=pd.DataFrame(np.asarray(z,float))
    return (frame-frame.groupby(np.asarray(groups)).transform('mean')).to_numpy()

def residual(data,tr,te,z,v,seed,cfg):
    # Each map learns the predictable portion of predicted exposure, never yield.
    def predict(i,query):
        rows=tr[i]
        pr=ProjectedInputs(cfg['yield_genotype_components'],cfg['yield_environment_components'],seed).fit(data,rows)
        def design(ix):
            return interaction_design(*pr.rows(data,ix)).astype(float)
        sc=StandardScaler()
        fit=Ridge(alpha=10.,solver='cholesky').fit(sc.fit_transform(design(rows)),z[i])
        return fit.predict(sc.transform(design(query)))
    groups=data.records.loc[tr,'Experiment'].to_numpy()
    train=np.empty_like(z,dtype=float)
    for i,j in GroupKFold(5).split(z,groups=groups):
        train[j]=z[j]-predict(i,tr[j])
    return train,v-predict(np.arange(len(tr)),te)

def associate(df,columns,tag):
    out=[]
    for col in columns:
        sub=df[[col,'delta_pcc']].replace([np.inf,-np.inf],np.nan).dropna()
        n=len(sub)
        rho=p=np.nan
        if n>=6 and sub.nunique().min()>1:
            x,y=rankdata(sub.to_numpy(),axis=0).T
            x=x-x.mean();y=y-y.mean()
            x/=np.linalg.norm(x); y/=np.linalg.norm(y)
            rho=x@y
            rng=np.random.default_rng(20261228)
            perm=rng.permuted(np.tile(y,(9999,1)),axis=1)
            p=(1+np.sum(abs(perm@x)>=abs(rho)-1e-12))/10000
        out.append(dict(comparison=tag,feature=col,n=n,spearman=rho,permutation_p=p))
    return out

def adjust(rows):
    f=pd.DataFrame(rows)
    s=f.permutation_p.dropna().sort_values()
    f['bh_q']=np.nan
    f.loc[s.index,'bh_q']=np.minimum.accumulate((s.values*len(s)/np.arange(1,len(s)+1))[::-1])[::-1].clip(0,1)
    return f

def ng_analysis(r,d,out):
    base=r.loc[r.scenario=='cross_validation'].copy()
    features=[]
    for trait in ['anthesis','silking']:
        k=next((k for k in [trait,trait+'_yield'] if k in base),None)
        if not k: raise ValueError('Missing measured '+trait)
        base[trait]=pd.to_numeric(base[k],errors='coerce')
        features.append(trait)
    stats=base.groupby('Experiment')[features].std().add_suffix('_sd')
    stats=stats.join(base.groupby('Experiment')[features].count().add_suffix('_n'))
    rows=[];all_env=[]
    for sc in ['cv0','cv1','cv00']:
        sel=d[d.scenario==sc]
        key=['Experiment','split']
        if sel.duplicated(key+['seed']).any() or not sel.groupby(key).size().eq(3).all() or sel.split.nunique()!=10:
            raise ValueError('NG paired runs incomplete: '+sc)
        np.testing.assert_allclose(sel.pcc_full-sel.pcc_no_stage,sel.pcc_delta,atol=1e-9)
        a=sel.groupby(key).pcc_delta.mean().groupby(level=0).agg(['mean','count']).rename(columns={'mean':'delta_pcc','count':'splits'})
        t=a.join(stats,how='left',validate='1:1')
        if t.anthesis_n.isna().any(): raise ValueError('NG environment ID mismatch')
        all_env.append(t.assign(scenario=sc))
        rows+=associate(t,['anthesis_sd','silking_sd'],'NG_'+sc+'_full_vs_no_stage')
    pd.concat(all_env).to_csv(out/'ng_environment.csv')
    return rows

def weather(data,tr,te,cache):
    r=data.records.loc[te]
    ii=np.sort(r.environment_index.unique())
    names=list(data.environment_feature_names)
    x=data.environment_sequences[ii]
    f=pd.DataFrame(index=pd.Index(np.array(data.environment_ids)[ii],name='Experiment'))
    for k in ['T2M_MAX','GWETROOT','VPD_KPA']:
        a=x[:,:,names.index(k)]
        f[k+'_sd']=np.nanstd(a,axis=1,ddof=1)
        f[k+'_days']=np.isfinite(a).sum(axis=1)
    z=np.mean([StandardScaler().fit(u).transform(v) for u,v in cache.values()],axis=0)
    f['predicted_Z_spread']=pd.DataFrame(z).groupby(r.Experiment.to_numpy()).std().mean(axis=1)
    return f
