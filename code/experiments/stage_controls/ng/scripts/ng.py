from pathlib import Path
from dataclasses import replace
import os,sys,traceback,hashlib,json,zipfile,time
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'src'))
import pandas as pd,numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from gpace.data import GPACEData,EXPOSURE_COLUMNS
from gpace.models import make_exposure_model
from ablation_models import StageAblationYieldModel
from stage import center,associate,adjust
from paired_statistics import environment_statistics,summarize_draws
D=Path(os.environ['GPACE_PROCESSED']).resolve()/'NG'
cfg=json.loads((P/'config/ng_day100.json').read_text())
device=os.getenv('DEVICE','cpu')
seeds=[2026,2027,2028]
models=['no_stage','full','centered','fixed32','PCA11']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def load():
    check(json.loads((D/'source_file_sha256.json').read_text())==json.loads((P/'config/expected_input_sha256.json').read_text())['ng'],'input version')
    kw=dict(dtype={'Experiment':str,'Variety_ID':str})
    r=pd.read_csv(D/'records.csv',**kw)
    b=pd.read_csv(D/'split_assignments.csv',**kw)
    check(np.array_equal(r.row_index,r.index) and r.record_id.is_unique and len(r)==6757,'rows')
    check(b.row_index.between(0,len(r)-1).all(),'indices')
    for c in ['Experiment','Variety_ID','record_id']:
        check(np.array_equal(r[c].values[b.row_index],b[c].values),c)
    with np.load(D/'genotypes.npz') as g,np.load(D/'environment_sequences.npz') as e:
        check(np.array_equal(g['genotype_ids'][r.genotype_index],r.Variety_ID),'G axis')
        check(np.array_equal(e['environment_ids'][r.environment_index],r.Experiment) and e['values'].shape==(37,100,23),'E axis')
        data=GPACEData(r,tuple(g['genotype_ids']),g['values'],tuple(g['marker_names']),tuple(e['environment_ids']),e['values'],e['lengths'],tuple(e['feature_names']),pd.DataFrame(),pd.DataFrame(),{})
    return data,b
def groups(r,b,s):
    x=b[(b.split==s)&(b.protocol==('supplied_cv' if s else 'external'))]
    expected={'train':4000,'cv0':1000,'cv1':920,'cv00':230} if s else {'train':6150,'external_g_ne':383,'external_ng_ne':224}
    check(x.role.value_counts().to_dict()==expected and x.row_index.is_unique,'split counts')
    roles={k:x.loc[x.role==k,'row_index'].to_numpy(int) for k in expected}
    tr=roles.pop('train')
    for k,q in roles.items():
        for col,seen in [('Experiment',k=='cv1'),('Variety_ID',k in ('cv0','external_g_ne'))]:
            check((r.loc[q,col].isin(r.loc[tr,col])==seen).all(),k+' '+col)
    return tr,roles
def pca(d,tr):
    x=d.environment_sequences.reshape(len(d.environment_ids),-1)
    ii=d.records.environment_index.values
    i=np.unique(ii[tr])
    x=SimpleImputer().fit(x[i]).transform(x)
    x=StandardScaler().fit(x[i]).transform(x)
    return PCA(n_components=11,svd_solver='full').fit(x[i]).transform(x)[ii]
def panel(d,tr):
    g=np.unique(d.records.loc[tr,'genotype_index'])
    return np.sort(np.random.default_rng(20261228).choice(g,32,replace=False))
def predict_with_reference(m,d,idx,refs):
    r=d.records.loc[idx]
    env,pos=np.unique(r.environment_index,return_inverse=True)
    ref=pd.DataFrame({'environment_index':np.repeat(env,len(refs)),'genotype_index':np.tile(refs,len(env))})
    z=m.predict(d,idx)
    avg=m.predict(replace(d,records=ref),ref.index.to_numpy()).reshape(len(env),len(refs),11).mean(1)
    return z,z-avg[pos]
def exposures(d,tr,te,refs,base,path):
    train=d.records.loc[tr]
    out=np.zeros((2,len(tr),11)); count=np.zeros(len(tr))
    def run(name,fit,idx,key):
        file=path/(name+'.npz')
        if not file.exists():
            print('TCN',name,'fit',len(fit),'predict',len(idx),time.strftime('%H:%M:%S'))
            net=make_exposure_model('tcn_film',key,**dict(cfg['stage_params'],device=device)).fit(d,fit)
            z=np.stack(predict_with_reference(net,d,idx,refs))
            check(np.isfinite(z).all(),'nonfinite exposure')
            tmp=file.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,z=z,fit=fit,idx=idx,refs=refs)
            tmp.replace(file)
        with np.load(file) as a:
            for k,v in [('fit',fit),('idx',idx),('refs',refs)]:check(np.array_equal(a[k],v),'cache '+k)
            z=a['z']
            check(z.shape==(2,len(idx),11) and np.isfinite(z).all(),'Z')
            return z
    for ax,key in enumerate(['Variety_ID','Experiment']):
        g=train[key].astype(str).values; un=np.unique(g)
        np.random.default_rng(base+ax).shuffle(un)
        for j,h in enumerate(np.array_split(un,3)):
            mask=np.isin(g,h)
            out[:,mask,:]+=run(f'a{ax}f{j}',tr[~mask],tr[mask],base+ax*100+j)
            count[mask]+=1
    check((count==2).all(),'OOF counts')
    return out/2,run('final',tr,te,base+999)
def fit_task(d,tr,roles,s,seed,path,pc,refs):
    r=d.records
    te=np.concatenate(list(roles.values()))
    # Mask all nontraining labels before neural or yield fitting.
    masked=r.copy()
    masked.loc[~r.index.isin(tr),['grain.yield',*EXPOSURE_COLUMNS]]=np.nan
    train_data=replace(d,records=masked)
    (z,u),(v,w)=exposures(train_data,tr,te,refs,seed+(s or 99)*1000,path)
    centered=np.vstack([center(v[np.isin(te,q)],r.loc[q,'Experiment']) for q in roles.values()])
    variants=[(None,None),(z,v),(center(z,r.loc[tr,'Experiment']),centered),(u,w),(pc[tr],pc[te])]
    for label,(x,y) in zip(models,variants):
        dest=path/(label+'.csv')
        if dest.exists():continue
        print('HEAD',label)
        model=StageAblationYieldModel(mode=cfg['yield_mode'],genotype_components=16,environment_components=12,alpha=10.,head='catboost',head_params=dict(cfg['yield_params'],task_type='CPU',thread_count=6),random_state=seed+(s or 99)*100,device='cpu',include_stage=x is not None)
        model.fit(train_data,tr,x)
        pred=model.predict(train_data,te,y)
        check(np.isfinite(pred).all(),'nonfinite yield')
        frame=r.loc[te,['record_id','Experiment','Variety_ID','grain.yield']].rename(columns={'grain.yield':'observed'}).copy()
        frame['scenario']=np.concatenate([np.repeat(k,len(q)) for k,q in roles.items()])
        frame=frame.assign(split=s,seed=seed,model=label,predicted=pred)
        tmp=dest.with_suffix('.tmp')
        frame.to_csv(tmp,index=False,float_format='%.17g')
        tmp.replace(dest)
def report(raw,r,out):
    keys=['scenario','split','model','Experiment','Variety_ID','record_id']
    g=raw.groupby(keys)
    check(g.size().eq(3).all() and g.seed.nunique().eq(3).all() and g["observed"].nunique().eq(1).all(),'seed mismatch')
    ens=g[['observed','predicted']].mean().reset_index()
    env=[];summ=[]
    for (sc,s),rows in ens.groupby(['scenario','split']):
        check(rows.groupby('record_id').model.nunique().eq(len(models)).all(),'unpaired')
        f=environment_statistics(rows).assign(scenario=sc,split=s)
        env.append(f)
        for m,a in f.groupby('model'):
            masks={k:np.isfinite(a[k].values) for k in ['pcc','spearman','top10_efficiency','top20_efficiency']}
            met=summarize_draws(a,np.arange(len(a))[None,:],masks)
            summ.append(dict(scenario=sc,split=s,model=m,n=a.n.sum(),**{k:v[0] for k,v in met.items()}))
    f=pd.concat(env,ignore_index=True)
    f.to_csv(out/'environment.csv',index=False)
    t=pd.DataFrame(summ)
    t.to_csv(out/'split_metrics.csv',index=False)
    t.drop(columns='split').groupby(['scenario','model']).mean().to_csv(out/'summary.csv')
    assoc=[];boot=[];alls=[]
    features={}
    for k in ['anthesis','silking']:
        col=next((c for c in [k,k+'_yield'] if c in r),None)
        if col:features[k+'_sd']=r[r.scenario=='cross_validation'].groupby('Experiment')[col].std()
    for sc,sub in f.groupby('scenario'):
        for left,right in [('centered','no_stage'),('centered','full'),('centered','PCA11'),('fixed32','centered'),('fixed32','no_stage'),('fixed32','PCA11')]:
            def get(m):
                return sub[sub.model==m].set_index(['Experiment','split'])[['pcc','top10_gain','top10_recall','top20_gain','rmse']]
            diff=(get(left)-get(right)).groupby(level=0).mean().add_prefix('delta_')
            tag=sc+'_'+left+'_vs_'+right
            if sc.startswith('cv') and features:
                diff=diff.join(pd.DataFrame(features))
                if right=='no_stage':assoc.extend(associate(diff,list(features),tag))
            alls.append(diff.assign(comparison=tag))
            for k in [c for c in diff if c.startswith('delta_')]:
                x=diff[k].dropna().values
                if len(x)==0:continue
                vals=np.random.default_rng(20261016).choice(x,size=(5000,len(x))).mean(1)
                lo,hi=np.quantile(vals,[.025,.975])
                boot.append([tag,k,len(x),x.mean(),lo,hi,int(np.sum(x<0 if k=='delta_rmse' else x>0))])
    pd.concat(alls).to_csv(out/'environment_deltas.csv')
    pd.DataFrame(boot,columns=['comparison','metric','n_env','delta','low','high','wins']).to_csv(out/'paired.csv',index=False)
    if assoc:adjust(assoc).to_csv(out/'association.csv',index=False)
    if len(assoc)!=12:print('Check available NG phenology traits',list(features))
def main():
    import torch,catboost,sklearn
    check(device in ['cpu','cuda'] and (device=='cpu' or torch.cuda.is_available()),'DEVICE must be cpu or available cuda')
    torch.set_num_threads(6)
    ver=(sys.executable,sys.version,torch.__version__,catboost.__version__,sklearn.__version__,np.__version__,pd.__version__,device)
    print(ver)
    data,b=load()
    h=hashlib.sha256(repr(ver).encode())
    for p in sorted([*D.glob('*'),*P.glob('config/*'),*P.glob('scripts/*.py'),*P.glob('src/gpace/*.py')]):
        if p.is_file():h.update(p.read_bytes())
    work=P/'results'/h.hexdigest()[:16];work.mkdir(exist_ok=True)
    jobs=[1,0,*range(2,11)]
    checklist=[]
    for s in jobs:
        tr,roles=groups(data.records,b,s)
        check(np.isfinite(data.records.loc[tr,list(EXPOSURE_COLUMNS)].to_numpy(float)).all(),'missing training exposure')
        refs=panel(data,tr)
        checklist.extend([[s,i,data.genotype_ids[i]] for i in refs])
        print('split',s,'train',len(tr),{k:len(q) for k,q in roles.items()})
    pd.DataFrame(checklist,columns=['split','index','Variety_ID']).to_csv(OUT/'panels.csv',index=False)
    if '--audit' in sys.argv:print('AUDIT OK');return
    raw=[]
    for s in jobs:
        tr,roles=groups(data.records,b,s)
        pc=pca(data,tr)
        refs=panel(data,tr)
        for seed in seeds:
            print('SPLIT',s,'SEED',seed,flush=True)
            path=work/f's{s}_{seed}';path.mkdir(exist_ok=True)
            fit_task(data,tr,roles,s,seed,path,pc,refs)
            for label in models:
                f=pd.read_csv(path/(label+'.csv'),dtype={'Experiment':str,'Variety_ID':str})
                q=np.concatenate(list(roles.values()))
                check(np.array_equal(f.record_id,data.records.loc[q,'record_id']) and f.model.eq(label).all() and f.seed.eq(seed).all() and np.isfinite(f.predicted).all(),'invalid saved predictions')
                np.testing.assert_allclose(f.observed,data.records.loc[q,'grain.yield'],atol=1e-10,rtol=0)
                raw.append(f)
        report(pd.concat(raw,ignore_index=True),data.records,OUT)
        pack()
        print('FINISHED split',s)
        if '--pilot' in sys.argv:print('PILOT ONLY');return
    print('COMPLETE 33/33')
def pack():
    name='NG_review'
    tmp=P/(name+'.tmp')
    with zipfile.ZipFile(tmp,'w',8) as z:
        for p in [*OUT.glob('*.csv'),OUT/'run.log',P/'config/G2F_centered_vs_PCA11.csv']:
            z.write(p,p.name)
    tmp.replace(P/(name+'.zip'))
if __name__=='__main__':
    OUT=P/'results'/time.strftime('report_%Y%m%d_%H%M%S')
    OUT.mkdir(parents=True)
    class Tee:
        stream=open(OUT/'run.log','w')
        def write(self,x):sys.__stdout__.write(x);self.stream.write(x);self.stream.flush()
        def flush(self):sys.__stdout__.flush()
    sys.stdout=Tee()
    try:main()
    except Exception:
        traceback.print_exc(file=sys.stdout);sys.exit(1)
    finally:pack()
