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
from stage import center,residual,associate,adjust,ng_analysis,weather
def main():
    print(sys.executable,sys.version)
    for pkg in ['numpy','pandas','scikit-learn','catboost','scipy','joblib','threadpoolctl']:
        try: print(pkg,md.version(pkg))
        except md.PackageNotFoundError: print(pkg,'missing')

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
    associations=[]
    try:
        ngfile=P/'config/NG_paired.csv'
        print('NG source',ngfile,a.sha256(ngfile))
        associations=ng_analysis(dataset('NG')[0],pd.read_csv(ngfile),O)
    except Exception:
        print('NG unavailable; G2F continues')
        traceback.print_exc(file=sys.stdout)
    f=weather(data,tr,te,cache)
    f.to_csv(O/'weather.csv')
    if '--audit' in sys.argv:
        print('AUDIT ONLY');return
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
    preds={}
    for label in ['no_stage','full','centered','residual']:
        frames=[]
        for seed in S:
            dst=folder/f'{label}_{seed}.csv'
            if not dst.exists():
                u,v=cache[seed]
                print('FIT',label,seed)
                if label=='centered':
                    u=center(u,r.loc[tr,'Experiment'])
                    v=center(v,r.loc[te,'Experiment'])
                if label=='residual':
                    u,v=residual(data,tr,te,u,v,seed,cfg)
                inc=label!='no_stage'
                params=dict(cfg['yield_params'],task_type='CPU',thread_count=6)
                m=a.StageAblationYieldModel(mode='mean_residual_hybrid',genotype_components=cfg['yield_genotype_components'],environment_components=cfg['yield_environment_components'],alpha=10.,head='catboost',head_params=params,random_state=seed,device='cpu',include_stage=inc)
                m.fit(data,tr,u if inc else None)
                pred=m.predict(data,te,v if inc else None)
                require(np.isfinite(pred).all(),'invalid prediction')
                frame=expected.copy()
                frame['predicted']=pred; frame['seed']=seed;frame['model']=label
                a.atomic_csv(dst,frame)
                del m;gc.collect()
            frame=pd.read_csv(dst,dtype={'Experiment':str,'Variety_ID':str})
            a.check_prediction(frame,expected,label,seed)
            frames.append(frame)
        preds[label]=pd.concat(frames,ignore_index=True)
    summaries=[];diffs=[];envs=[]
    for test,ref in [('full','no_stage'),('centered','no_stage'),('residual','no_stage'),('centered','full'),('residual','full')]:
        pair=pd.concat([preds[test].assign(model=a.FULL),preds[ref].assign(model=a.ABLATION)])
        _,env,summ,diff=a.compare(pair,S,5000,20261016)
        tag=test+'_vs_'+ref
        summ.model=summ.model.map({a.FULL:test,a.ABLATION:ref})
        summaries.append(summ.assign(comparison=tag))
        diff=diff.rename(columns={'full':'test_value','no_stage':'reference_value','difference_full_minus_no_stage':'delta','bootstrap_fraction_favoring_full':'fraction_favoring_test'})
        diffs.append(diff.assign(comparison=tag))
        t=env[env.model==a.FULL].set_index('Experiment')
        b=env[env.model==a.ABLATION].set_index('Experiment')
        joined=f.join(t[['n','pcc','rmse','top10_gain','top10_recall','top20_gain']]).assign(comparison=tag)
        for k in ['pcc','rmse','top10_gain','top10_recall','top20_gain']:
            joined['delta_'+k]=t[k]-b[k]
        envs.append(joined)
        if ref=='no_stage':
            associations+=associate(joined,['T2M_MAX_sd','GWETROOT_sd','VPD_KPA_sd','predicted_Z_spread'],'G2F_'+tag)
    sm=pd.concat(summaries,ignore_index=True)
    print(sm.drop_duplicates('model').to_string(index=False))
    ref=pd.read_csv(P/'config/previous.csv').set_index('model')
    keys=['pcc','r2','rmse','within_environment_pcc','top10_gain','top10_recall']
    gap=sm[sm.comparison=='full_vs_no_stage'].set_index('model')[keys]-ref[keys]
    gap.to_csv(O/'reproduction_delta.csv')
    print('Max abs difference from previous baselines',gap.abs().max().max())
    sm.to_csv(O/'summary.csv',index=False)
    pd.concat(diffs).to_csv(O/'difference.csv',index=False)
    pd.concat(envs).to_csv(O/'environments.csv')
    adjust(associations).to_csv(O/'heterogeneity.csv',index=False)
    print('COMPLETE' if len(associations)==18 else 'G2F COMPLETE; CHECK NG')
if __name__=='__main__':
    O.mkdir(exist_ok=True)
    for k in ['summary','difference','environments','heterogeneity','weather','ng_environment','reproduction_delta']:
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
        with zipfile.ZipFile(P/'stage_review.zip','w',zipfile.ZIP_DEFLATED) as f:
            for x in [O/'run.log',*O.glob('*.csv')]: f.write(x,x.name)
