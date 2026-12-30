import ng as n
from ng import np,pd,Path
import tempfile
rng=np.random.default_rng(7)
class Stage:
    def fit(self,d,i):
        assert d.records.loc[i,'grain.yield'].notna().all()
        return self
    def predict(self,d,i):
        a=d.records.loc[i]
        return (a.genotype_index.values[:,None]+a.environment_index.values[:,None])*np.arange(1,12)
class Head:
    def __init__(self,**kw):pass
    def fit(self,d,i,x):
        assert x is None or x.shape==(len(i),11)
    def predict(self,d,i,y):
        assert d.records.loc[i,'grain.yield'].isna().all()
        return rng.normal(size=len(i))
n.make_exposure_model=lambda *a,**k:Stage()
n.StageAblationYieldModel=Head
r=pd.DataFrame({'genotype_index':np.tile(np.arange(40),20),'environment_index':np.repeat(np.arange(20),40)})
r['Variety_ID']='g'+r.genotype_index.astype(str);r['Experiment']='e'+r.environment_index.astype(str)
r['record_id']=r.index;r['scenario']='cross_validation'
for c in [*n.EXPOSURE_COLUMNS,'grain.yield','anthesis','silking']:r[c]=rng.normal(size=len(r))
d=n.GPACEData(r,(),None,(),tuple(range(20)),rng.normal(size=(20,100,23)),None,(),None,None,{})
idx=lambda e,g:r.index[((r.environment_index<13)==e)&((r.genotype_index<32)==g)].values
tr=idx(True,True)
roles=dict(cv0=idx(False,True),cv1=idx(True,False),cv00=idx(False,False))
refs=n.panel(d,tr)
with tempfile.TemporaryDirectory() as root:
    root=Path(root)
    frames=[]
    for seed in n.seeds:
        p=root/str(seed);p.mkdir()
        n.fit_task(d,tr,roles,1,seed,p,n.pca(d,tr),refs)
        for label in n.models:frames.append(pd.read_csv(p/(label+'.csv')))
    n.report(pd.concat(frames,ignore_index=True),r,root)
    assert len(pd.read_csv(root/'paired.csv'))==90
    assert len(pd.read_csv(root/'association.csv'))==12
    z,w=n.predict_with_reference(Stage(),d,roles['cv0'],refs)
    np.testing.assert_allclose(w.reshape(7,32,11).mean(1),0)
print('SMOKE OK')
