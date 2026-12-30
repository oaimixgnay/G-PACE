import check as c
import numpy as np,pandas as pd
from types import SimpleNamespace
rng=np.random.default_rng(777)
r=pd.DataFrame(dict(Experiment=np.repeat(np.arange(22),10),environment_index=np.repeat(np.arange(22),10),genotype_index=np.tile(np.arange(10),22)))
data=SimpleNamespace(records=r,genotype_matrix=rng.integers(0,3,(10,20)),environment_sequences=rng.normal(size=(22,100,10)))
tr=np.arange(200);te=np.arange(200,220)
z=rng.normal(size=(200,11));v=rng.normal(size=(20,11))
cfg=dict(yield_genotype_components=4,yield_environment_components=4)
u,w=c.residual(data,tr,te,z,v,42,cfg)
data.environment_sequences[-2:]+=4
u2,w2=c.residual(data,tr,te,z,v+1,42,cfg)
np.testing.assert_allclose(u,u2)
assert w.shape==(20,11)
np.testing.assert_allclose(c.center(v,r.Experiment[te]).reshape(2,10,11).mean(1),0,atol=1e-10)
d=pd.read_csv(c.P/'config/NG_paired.csv')
t=pd.DataFrame({'Experiment':np.repeat(d.Experiment.unique(),10),'scenario':'cross_validation'})
t['anthesis']=rng.normal(size=len(t));t['silking']=rng.normal(size=len(t))
import tempfile
with tempfile.TemporaryDirectory() as td:
 f=c.adjust(c.ng_analysis(t,d,c.Path(td)))
 assert len(f)==6 and f.bh_q.between(0,1).all()
print('OK')
