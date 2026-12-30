"""Check Tables S26–S31 from archived split, model and environment statistics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/source_data/stage_controls"
MODELS = {"G-PACE":"full","No-stage":"no_stage","PCA-11":"PCA11",
          "Centered":"centered","Residual":"residual","Fixed panel (32)":"fixed32"}
METRICS = {"Within-environment PCC":"pcc","Top-10% gain":"top10_gain",
           "Top-10% recall":"top10_recall","Top-20% gain":"top20_gain"}
CORE = ["within_environment_pcc","rmse","top10_gain","top10_recall","top20_gain"]

def load(name):
    return pd.read_csv(DATA / (name+".csv"), float_precision="round_trip")

def scenario(label):
    return label.lower().replace(" ","_").replace("–","_")

def check(label,got,ref,tol=1e-9):
    np.testing.assert_allclose(np.asarray(got,float),np.asarray(ref,float),atol=tol,rtol=0,err_msg=str(label),equal_nan=True)

def bootstrap(x):
    x = np.asarray(x,float)
    means = np.random.default_rng(20261016).choice(x,(5000,len(x))).mean(axis=1)
    return [x.mean(), *np.quantile(means,[.025,.975])]

def paired(ng,g2f,sc,ctrl,metric):
    if sc == "G2F 2024":
        frame = g2f[g2f.control==ctrl]
        wide = frame.pivot(index="Experiment",columns="model",values=metric)
        delta = wide.g_pace_full-wide[ctrl]
    else:
        frame = ng[ng.scenario==scenario(sc)]
        wide = frame.pivot(index=["Experiment","split"],columns="model",values=metric)
        delta = (wide.full-wide[ctrl]).groupby(level=0).mean()
    if delta.isna().any():
        raise ValueError((sc,ctrl,metric))
    return [len(delta), *bootstrap(delta)]

def audit(processed,table):
    if processed:
        root=processed/"NG"
        r=pd.read_csv(root/"records.csv",dtype={"Variety_ID":str})
        s=pd.read_csv(root/"split_assignments.csv")
        cohort=r.iloc[s.loc[s.role=="external_ng_ne","row_index"]]
        if len(cohort)!=224 or cohort.Variety_ID.nunique()!=56 or cohort.duplicated(["Variety_ID","Experiment"]).any():
            raise ValueError("Unexpected external cohort")
        with np.load(root/"environment_sequences.npz",allow_pickle=False) as a:
            z=dict(zip(a["environment_ids"],a["values"]))
    else:
        traits=load("review_ng_traits").set_index("trait")
        daily=load("review_ng_daily").query("channel=='ALL'").set_index(["env1","env2"])
    for name,count,same,pair,overlap,unequal,missing in table.itertuples(index=False,name=None):
        if name=="Daily inputs":
            i,j=pair.split(" / ")
            if processed:
                x,y=z[i],z[j]
                mask=np.isfinite(x)&np.isfinite(y)
                vals=[mask.sum(),(x[mask]!=y[mask]).sum(),(np.isfinite(x)!=np.isfinite(y)).sum()]
            else:
                vals=daily.loc[(i,j),["paired","unequal","missing_mask_diff"]]
            check(pair,vals,[overlap,unequal,missing])
        else:
            if processed:
                g=cohort.groupby("Variety_ID")[name]
                vals=[cohort[name].count(),((g.count()==4)&(g.nunique()==1)).sum()]
            else:
                vals=traits.loc[name,["nonmissing","identical_all_four"]]
            check(name,vals,[count,same])

def associations(tab,variants):
    initial=load("stage_review_ng_environment")
    follow=load("NG_review_environment_deltas")
    for family,rows in tab.groupby("Test family"):
        pv=[]
        for _,sc,model,col,n,rho,p,q in rows.itertuples(index=False,name=None):
            tag=MODELS[model]+"_vs_no_stage"
            if sc=="G2F":
                frame=variants[variants.comparison==tag]
            elif model=="G-PACE":
                frame=initial[initial.scenario==sc.lower()]
            else:
                frame=follow[follow.comparison==sc.lower()+"_"+tag]
            x,y=rankdata(frame[[col,"delta_pcc"]].dropna().to_numpy(),axis=0).T
            x-=x.mean()
            y-=y.mean()
            x/=np.linalg.norm(x)
            y/=np.linalg.norm(y)
            perms=np.random.default_rng(20261228).permuted(np.tile(y,(9999,1)),axis=1)
            prob=(1+(abs(perms@x)>=abs(x@y)-1e-12).sum())/10000
            check((sc,model,col),[len(x),x@y,prob],[n,rho,p])
            pv.append(prob)
        ix=np.argsort(pv)
        bh=np.minimum.accumulate((np.array(pv)[ix]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]
        check(family,bh.clip(0,1),rows["BH q"].to_numpy()[ix])

def main(processed):
    tables={i:load(f"Table_S{i}") for i in range(26,32)}
    check("row counts",[len(t) for t in tables.values()],[18,48,10,24,18,30])
    ng=load("NG_review_split_metrics").groupby(["scenario","model"]).mean(numeric_only=True)
    g=load("review_summary").drop_duplicates("model").set_index("model")
    v=load("stage_review_summary").drop_duplicates("model").set_index("model")
    env=load("stage_review_environments")
    for sc,model,*vals in tables[26].itertuples(index=False,name=None):
        m=MODELS[model]
        row=g.loc["g_pace_full" if m=="full" else m] if sc=="G2F 2024" else ng.loc[(scenario(sc),m)]
        check((sc,m),row[["n","pcc","r2","rmse","within_environment_pcc",*CORE[2:]]],vals,5.1e-7)
    print("PASS S26: matched summary metrics")
    ne,ge=load("NG_review_environment"),load("review_environments")
    for sc,control,metric,*vals in tables[27].itertuples(index=False,name=None):
        check((sc,control,metric),paired(ne,ge,sc,MODELS[control],METRICS[metric]),vals,5.1e-7)
    print("PASS S27: 48 paired comparisons")
    for typ,value,*vals in tables[28].itertuples(index=False,name=None):
        name=("g_pace_full" if value==.03 else f"w{value:g}") if typ=="Stage scale" else f"calendar100_roll{value:g}"
        check(name,g.loc[name,CORE],vals)
    print("PASS S28: scale and timing")
    for sc,model,*vals in tables[29].itertuples(index=False,name=None):
        m=MODELS[model]
        row=v.loc[m] if sc=="G2F 2024" else ng.loc[(scenario(sc),m)]
        stats=[np.nan]*3
        if sc=="G2F 2024" and m!="no_stage":
            stats=bootstrap(env.loc[env.comparison==m+"_vs_no_stage","delta_top10_gain"])
        check((sc,m),[*row[CORE],*stats],vals)
    print("PASS S29: variants and gain intervals")
    audit(processed,tables[30])
    print("PASS S30:", "processed data" if processed else "archived audit")
    associations(tables[31],env)
    print("PASS S31: 30 correlations, permutation tests and two BH families")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed",type=Path,help="Extracted data root containing NG/ and G2F/")
    main(parser.parse_args().processed)
