import sys, os, json, itertools, zipfile, traceback, hashlib, gc, importlib.metadata as md
from pathlib import Path
import run_stage_ablation as a
from gpace.data import GPACEData, EXPOSURE_COLUMNS
from gpace.g2f import _exposure_vector
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np, pandas as pd
P=a.PACKAGE
R=P.parent
D=Path(os.environ['GPACE_PROCESSED']).resolve()
O=P/'results'
S=[2026,2027,2028]
def read(p): return json.loads(p.read_text())
def require(ok,msg):
    if not ok: raise ValueError(msg)
def dataset(name):
    d=D/name
    require(read(d/'source_file_sha256.json')==read(P/'config/expected_input_sha256.json')[name.lower()],name+' input metadata mismatch')
    kw=dict(dtype={'Experiment':str,'Variety_ID':str})
    r=pd.read_csv(d/'records.csv',**kw)
    b=pd.read_csv(d/'split_assignments.csv',**kw)
    require(np.array_equal(r.row_index,r.index) and r.record_id.is_unique,'row identity')
    for c in ['record_id','Experiment','Variety_ID']:
        require(np.array_equal(r[c].values[b.row_index],b[c].values),c+' split mismatch')
    with np.load(d/'environment_sequences.npz',allow_pickle=False) as f:
        e=f['values']; ids=f['environment_ids']; names=f['feature_names']; lens=f['lengths']
    require(np.array_equal(ids[r.environment_index],r.Experiment) and e.shape[1]==100,'environment mapping')
    return r,b,e,ids,names,lens
def europe():
    r,b,e,ids,names,_=dataset('NG')
    t=r.loc[b.loc[b.role=='external_ng_ne','row_index']]
    require(len(t)==224 and t.Variety_ID.nunique()==56 and t.Experiment.nunique()==4 and not t.duplicated(['Experiment','Variety_ID']).any(),'NG cohort')
    stats=[]
    for c in ['grain.yield',*EXPOSURE_COLUMNS]:
        g=t.groupby('Variety_ID')[c]
        stats.append([c,t[c].count(),int(((g.count()==4)&(g.nunique()==1)).sum())])
    pd.DataFrame(stats,columns=['trait','nonmissing','identical_all_four']).to_csv(O/'ng_traits.csv',index=False)
    pairs=[]
    for i,j in itertools.combinations(sorted(t.environment_index.unique()),2):
        for n,x,y in [('ALL',e[i],e[j])]+[(n,e[i,:,k],e[j,:,k]) for k,n in enumerate(names)]:
            ok=np.isfinite(x)&np.isfinite(y)
            pairs.append([ids[i],ids[j],n,int(ok.sum()),int((x[ok]!=y[ok]).sum()),int((np.isfinite(x)!=np.isfinite(y)).sum()),np.array_equal(x,y,equal_nan=True)])
    q=pd.DataFrame(pairs,columns=['env1','env2','channel','paired','unequal','missing_mask_diff','identical'])
    q.to_csv(O/'ng_daily.csv',index=False)
    print(q[q.channel=='ALL'].to_string(index=False))
    require((q[q.channel=='ALL'].unequal>0).all(),'Inspect NG daily data before interpretation')
def controls(e,names,r,tr):
    ii=r.environment_index.values
    env=np.unique(ii[tr])
    def transform(x,pca=False):
        im=SimpleImputer(strategy='mean').fit(x[env])
        x=im.transform(x)
        if pca:
            x=StandardScaler().fit(x[env]).transform(x)
            pc=PCA(n_components=11,svd_solver='full').fit(x[env])
            x=pc.transform(x)
            print('PCA cumulative variance',pc.explained_variance_ratio_.sum())
        require(x.shape==(len(e),11) and np.isfinite(x).all(),'11D control')
        return x[ii]
    z={'PCA11':transform(e.reshape(len(e),-1),True)}
    p,s=np.rint(r.loc[tr,['pollen_dap','silk_dap']].median()).astype(int)
    shifts=np.random.default_rng(20261228).choice(np.arange(15,86),3,replace=False)
    print('Training medians',p,s,'circular offsets',shifts)
    for shift in [0,*shifts]:
        raw=np.stack([_exposure_vector(pd.DataFrame(np.roll(x,int(shift),axis=0),columns=names),p,s) for x in e])
        z['calendar100_roll'+str(shift)]=transform(raw)
    return z
def main():
    print(sys.executable,sys.version)
    for pkg in ['numpy','pandas','scikit-learn','catboost','scipy','joblib','threadpoolctl']:
        try: print(pkg,md.version(pkg))
        except md.PackageNotFoundError: print(pkg,'missing')
    europe()
    r,b,e,ids,names,lens=dataset('G2F')
    tr=b.loc[b.role=='train','row_index'].values
    te=b.loc[b.role=='test_2024','row_index'].values
    require(np.array_equal(np.sort(np.r_[tr,te]),r.index) and r.loc[tr,'Year'].between(2014,2023).all() and r.loc[te,'Year'].eq(2024).all() and r.loc[te,list(EXPOSURE_COLUMNS)].isna().all().all() and r.loc[te,'Experiment'].nunique()==22,'G2F split')
    print('train/test',len(tr),len(te))
    cfg=read(P/'config/g2f_tcn_film_frozen.json')
    source=Path(os.environ['GPACE_G2F_EVAL']).resolve()
    old=read(source/'g2f_run_manifest.json')
    require(old['status']=='complete' and all(old[k]==cfg[k] for k in ['stage_params','yield_params']) and old['config']['crossfit_folds']==3 and old['config']['stage_model']=='tcn_film' and old['config']['sequence_length']==100,'cache config')
    with np.load(D/'G2F/genotypes.npz',allow_pickle=False) as f:
        g=f['values']; gi=f['genotype_ids']; markers=f['marker_names']
    require(np.array_equal(gi[r.genotype_index],r.Variety_ID),'genotype mapping')
    data=GPACEData(r,tuple(gi),g,tuple(markers),tuple(ids),e,lens,tuple(names),pd.DataFrame(),pd.DataFrame(),read(D/'G2F/data_audit.json'))
    pred=pd.read_csv(source/'g2f_yield_predictions.csv',dtype={'Experiment':str,'Variety_ID':str})
    print('archived labels',pred.model.unique())
    pred=pred[pred.scenario=='external_2024']
    pred=pred[pred.model.isin(['cpam','g_pace','gpace','mean_residual_hybrid_catboost'])]
    require(pred.model.nunique()==1,'Ambiguous source labels')
    expected=r.loc[te,['record_id','Experiment','Variety_ID','grain.yield']].rename(columns={'grain.yield':'observed'})
    for seed in S: a.check_prediction(pred[pred.seed==seed],expected,pred.model.iloc[0],seed)
    print('source rows verified')
    cache={s:a.load_stage_features(data,tr,te,source,s) for s in S}
    print('Verified all 21 cache files')
    zs=controls(e,names,r,tr)
    if '--audit' in sys.argv: return
    import catboost
    h=hashlib.sha256()
    for path in sorted([*P.glob('scripts/*.py'),*P.glob('src/gpace/*.py'),*P.glob('config/*'),*(D/'G2F').glob('*')]):
        if path.is_file(): h.update(a.sha256(path).encode())
    h.update(str([md.version(k) for k in ('catboost','numpy','scikit-learn','pandas','scipy')]).encode())
    for pair in cache.values():
        for v in pair: h.update(v.tobytes())
    folder=O/h.hexdigest()[:16]
    folder.mkdir(exist_ok=True)
    print('Run',folder)
    predictions={}
    for label,w in [('full',.03),('no_stage',None),('PCA11',.03)]+[('w'+str(x),x) for x in [0,.1,.3,1,2]]+[(k,.03) for k in zs if k!='PCA11']:
        frames=[]
        for seed in S:
            dst=folder/f'{label}_{seed}.csv'
            if not dst.exists():
                u,v=(zs[label][tr],zs[label][te]) if label in zs else cache[seed]
                params=dict(cfg['yield_params'],task_type='CPU',thread_count=6,phenology_weight=w if w is not None else .03)
                print('FIT',label,seed)
                m=a.StageAblationYieldModel(mode='mean_residual_hybrid',genotype_components=cfg['yield_genotype_components'],environment_components=cfg['yield_environment_components'],alpha=10.,head='catboost',head_params=params,random_state=seed,device='cpu',include_stage=w is not None)
                m.fit(data,tr,u if w is not None else None)
                pred=m.predict(data,te,v if w is not None else None)
                require(np.isfinite(pred).all(),'invalid prediction')
                frame=r.loc[te,['record_id','Experiment','Variety_ID','grain.yield']].rename(columns={'grain.yield':'observed'}).copy()
                frame['predicted']=pred; frame['seed']=seed
                a.atomic_csv(dst,frame)
                del m; gc.collect()
            frames.append(pd.read_csv(dst,dtype={'Experiment':str,'Variety_ID':str}))
        predictions[label]=pd.concat(frames,ignore_index=True)
        if label=='full': continue
        pair=pd.concat([predictions['full'].assign(model=a.FULL),predictions[label].assign(model=a.ABLATION)])
        _,env,summ,diff=a.compare(pair,S,5000,20261016)
        for k,df in [('summary',summ),('difference',diff),('environments',env)]:
            df=df.rename(columns=lambda c:c.replace('no_stage','control')).replace({a.ABLATION:label})
            df['control']=label
            df.to_csv(folder/f'{k}_{label}.csv',index=False)
        print(summ.to_string(index=False))
        for k in ['summary','difference','environments']:
            pd.concat([pd.read_csv(x) for x in sorted(folder.glob(k+'_*.csv'))]).to_csv(O/(k+'.csv'),index=False)
    print('COMPLETE')
if __name__=='__main__':
    O.mkdir(exist_ok=True)
    for k in ['summary','difference','environments','ng_traits','ng_daily']:
        (O/(k+'.csv')).unlink(missing_ok=True)
    class Tee:
        def __init__(self): self.log=open(O/'run.log','w')
        def write(self,t): sys.__stdout__.write(t);self.log.write(t);self.log.flush()
        def flush(self): self.log.flush()
    sys.stdout=Tee()
    try: main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
    finally:
        with zipfile.ZipFile(P/'review.zip','w',zipfile.ZIP_DEFLATED) as f:
            for x in [O/'run.log',*O.glob('*.csv')]: f.write(x,x.name)
