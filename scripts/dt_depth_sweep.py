"""Tune a single regression tree and compare it with the random forest.

Builds the BatteryML dataset once from the dt config, then (1) sweeps
max_depth and min_samples_leaf with 4-fold CV on the training cells,
(2) reports CV RMSE and test RMSE at every setting, and (3) retrains the
chosen tree and the random forest over seeds 0-9.  Metrics are inverted
back to cycles via the dataset's label transformation, like BatteryML.

Usage (from the repo root, after the MATR data is processed):
    python scripts/dt_depth_sweep.py --dataset matr_1
    python scripts/dt_depth_sweep.py --dataset matr_2
"""
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from batteryml.pipeline import Pipeline, build_dataset, set_seed


def metrics(dataset, pred, data_type='test'):
    pred = torch.as_tensor(np.asarray(pred, dtype=np.float32))
    return {m: float(dataset.evaluate(pred, m, data_type=data_type))
            for m in ['RMSE', 'MAE', 'MAPE']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='matr_1')
    ap.add_argument('--folds', type=int, default=4)
    args = ap.parse_args()

    cfg = f'configs/baselines/sklearn/dt/{args.dataset}.yaml'
    pipe = Pipeline(config_path=cfg, workspace=None)
    dataset, _ = build_dataset(pipe.config, 'cpu')
    Xtr = dataset.train_data.feature.view(len(dataset.train_data.feature), -1).numpy()
    ytr = dataset.train_data.label.numpy()
    Xte = dataset.test_data.feature.view(len(dataset.test_data.feature), -1).numpy()
    print(f'train {Xtr.shape}, test {Xte.shape}')

    # ---- 1. hyper-parameter sweep (CV on training cells only) -------------
    grid = [dict(max_depth=d, min_samples_leaf=l)
            for d in [1, 2, 3, 4, 5, 6, 8, None]
            for l in [1, 2, 3, 5]]
    rows = []
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=0)
    for params in grid:
        cv_rmse = []
        for tr, va in kf.split(Xtr):
            t = DecisionTreeRegressor(random_state=0, **params).fit(Xtr[tr], ytr[tr])
            # CV RMSE in transformed (log, z-scored) units: used only to rank
            cv_rmse.append(np.sqrt(np.mean((t.predict(Xtr[va]) - ytr[va]) ** 2)))
        t = DecisionTreeRegressor(random_state=0, **params).fit(Xtr, ytr)
        test = metrics(dataset, t.predict(Xte))
        rows.append({**params, 'cv_rmse_z': np.mean(cv_rmse),
                     'test_RMSE': test['RMSE'], 'test_MAE': test['MAE'],
                     'test_MAPE': test['MAPE'], 'n_leaves': t.get_n_leaves()})
    sweep = pd.DataFrame(rows).sort_values('cv_rmse_z')
    print('\n=== sweep (sorted by CV RMSE) ===')
    print(sweep.to_string(index=False))
    sweep.to_csv(f'dt_sweep_{args.dataset}.csv', index=False)
    best = sweep.iloc[0][['max_depth', 'min_samples_leaf']].to_dict()
    best = {k: (None if pd.isna(v) else int(v)) for k, v in best.items()}
    print('\nCV-selected tree:', best)

    # ---- 2. seed variation: full tree vs tuned tree vs random forest -------
    models = {
        'Decision tree (full)': lambda: DecisionTreeRegressor(),
        'Decision tree (CV-tuned)': lambda: DecisionTreeRegressor(**best),
        'Random forest (BatteryML default)': lambda: RandomForestRegressor(),
    }
    out = []
    for name, make in models.items():
        per_seed = []
        for seed in range(10):
            set_seed(seed)
            m = make().fit(Xtr, ytr)
            per_seed.append(metrics(dataset, m.predict(Xte)))
        df = pd.DataFrame(per_seed)
        out.append({'model': name, **{f'{k} mean': df[k].mean() for k in df},
                    **{f'{k} std': df[k].std(ddof=0) for k in df}})
    res = pd.DataFrame(out)
    print('\n=== seeds 0-9 on test cells (cycles) ===')
    print(res.round(1).to_string(index=False))
    res.to_csv(f'dt_vs_rf_{args.dataset}.csv', index=False)

    # ---- 3. figure for the report: test RMSE vs depth ---------------------
    try:
        import matplotlib.pyplot as plt
        sub = sweep[sweep.min_samples_leaf == 1].copy()
        sub['depth'] = sub.max_depth.fillna(12)
        sub = sub.sort_values('depth')
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(sub.depth, sub.test_RMSE, 'o-', label='Test RMSE (cycles)')
        ax2 = ax.twinx()
        ax2.plot(sub.depth, sub.cv_rmse_z, 's--', color='gray', label='CV RMSE (z)')
        ax.set_xlabel('max_depth (12 = unlimited)')
        ax.set_ylabel('Test RMSE (cycles)')
        ax2.set_ylabel('4-fold CV RMSE (standardized)')
        fig.legend(loc='upper center', ncol=2, fontsize=7)
        fig.tight_layout()
        fig.savefig(f'dt_depth_{args.dataset}.pdf')
        print(f'saved dt_depth_{args.dataset}.pdf')
    except ImportError:
        pass


if __name__ == '__main__':
    main()
