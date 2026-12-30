import pandas as pd,numpy as np,zipfile,sys
from paired_statistics import summarize_draws
def pair(left,right):
 def frame(p,tag,m):
  with zipfile.ZipFile(p) as z:
   f=pd.read_csv(z.open('environments.csv'))
  return f[(f[tag]==m)&(f.model==m if 'model' in f else True)].set_index('Experiment').sort_index()
 a=frame(left,'comparison','centered_vs_no_stage')
 b=frame(right,'control','PCA11')
 assert len(a)==22 and a.index.equals(b.index) and a.index.is_unique
 np.testing.assert_array_equal(a.n,b.n)
 draws=np.vstack([np.arange(22),np.random.default_rng(20261016).integers(0,22,(5000,22))])
 def calc(f):
  mean=lambda x:np.asarray(x)[draws].mean(1)
  n=mean(f.n)
  mse=mean(f.n*f.rmse**2)/n
  out=dict(rmse=np.sqrt(mse),r2=1-mse/(mean(b.syy)/n-(mean(b.sy)/n)**2),within_environment_pcc=np.tanh(mean(np.arctanh(f.pcc))))
  return dict(out,**{k:mean(f[k]) for k in ['top10_gain','top10_recall','top20_gain']})
 x,y=calc(a),calc(b)
 for z,p,m in [(x,left,'centered'),(y,right,'PCA11')]:
  with zipfile.ZipFile(p) as arc: ref=pd.read_csv(arc.open('summary.csv')).set_index('model')
  for k in z:np.testing.assert_allclose(z[k][0],ref.loc[m,k],atol=1e-9)
 return pd.DataFrame([[k,x[k][0],y[k][0],x[k][0]-y[k][0],*np.nanquantile(x[k][1:]-y[k][1:],[.025,.975])] for k in x],columns=['metric','centered','PCA11','delta','lo','hi'])
if __name__=='__main__':pair(*sys.argv[1:3]).to_csv(sys.argv[3],index=False)
