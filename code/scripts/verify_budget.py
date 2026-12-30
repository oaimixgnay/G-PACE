"""Reproduce the aggregate phenotyping-only reference (Table S18) without saving individual draws."""
from pathlib import Path
import numpy as np
import pandas as pd

def simulate(source, seed=20260915, repeats=2000):
    keys = ['model','scenario','record_id','Experiment','Variety_ID']
    data = source[source.model == 'g_pace'].groupby(keys, as_index=False)['observed'].first()
    rng = np.random.default_rng(seed)
    rows = []
    for env, g in data.groupby('Experiment', sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        order = g.sort_values(['observed','Variety_ID'], ascending=[False,True], kind='stable').index.to_numpy()
        y = g.observed.to_numpy()[order]
        rank = np.argsort(order)
        for fraction in (.1,.2):
            k = int(np.ceil(n*fraction))
            ideal = y[:k].mean()-y.mean()
            for budget in (.1,.2,.3,.5,.7,1.):
                m = int(np.ceil(n*budget))
                if m < k:
                    continue
                draws = np.array([rng.choice(n, size=m, replace=False) for _ in range(repeats)])
                selected = np.partition(rank[draws], k-1, axis=1)[:,:k]
                gain = y[selected].mean()-y.mean()
                rows.append([fraction,budget,env,gain,gain/ideal if abs(ideal)>1e-12 else np.nan,(selected<k).mean()])
    df = pd.DataFrame(rows, columns=['selection_fraction','phenotyping_budget','Experiment','selection_gain','selection_efficiency','topk_recall'])
    return df.groupby(['selection_fraction','phenotyping_budget'], as_index=False).agg(environments=('Experiment','nunique'),selection_gain=('selection_gain','mean'),selection_efficiency=('selection_efficiency','mean'),topk_recall=('topk_recall','mean'))

if __name__ == '__main__':
    src = Path(__file__).resolve().parents[1]/'data/source_data'
    got = simulate(pd.read_csv(src/'g2f_combined_predictions.csv.gz'))
    ref = pd.read_csv(src/'g2f_phenotyping_budget_summary.csv')
    pd.testing.assert_frame_equal(got,ref,atol=1e-10,rtol=0)
    table = pd.read_csv(src/"stage_controls/Table_S18.csv")
    np.testing.assert_allclose(got.to_numpy(),table.to_numpy(),atol=1e-10,rtol=0)
    print('PASS: all',len(ref),'budget combinations reproduced with seed 20260915.')
