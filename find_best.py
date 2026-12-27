'''Load the MLflow run with the lowest out-of-fold cost (or highest PR-AUC) and smoke-check it.

Run from the project root: python find_best.py
'''

import mlflow
import pandas as pd

from src.config import load_config, resolve_tracking_uri
from src.predict import score

cfg = load_config()
mlflow.set_tracking_uri(resolve_tracking_uri(cfg))

runs = mlflow.search_runs(experiment_names=[cfg['mlflow']['experiment_name']])
finals = runs[runs['tags.stage'] == 'final'].sort_values('metrics.test_cost_at_threshold')
if finals.empty:
    raise SystemExit('No final run found. Run python -m src.train first.')

best = finals.iloc[0]
print(f'Best final run: {best["tags.mlflow.runName"]} ({best.run_id})')
print(f'  model        {best["tags.model_type"]} at threshold {float(best["params.threshold"]):.2f}')
print(f'  test cost    {best["metrics.test_cost_at_threshold"]:.0f} at the chosen threshold')
print(f'  test PR-AUC  {best["metrics.test_pr_auc"]:.4f}')

model = mlflow.sklearn.load_model(f'runs:/{best.run_id}/model')
bundle = {'model': model, 'threshold': float(best['params.threshold']),
          'features': cfg['features']['numeric'] + cfg['features']['categorical']}
examples = pd.DataFrame([
    {'age': 30, 'job': 'technician', 'marital': 'single', 'education': 'university.degree',
     'default': 'no', 'housing': 'yes', 'loan': 'no', 'contact': 'cellular', 'month': 'may',
     'day_of_week': 'mon', 'campaign': 2, 'pdays': 999, 'previous': 0, 'poutcome': 'nonexistent',
     'emp.var.rate': 1.1, 'cons.price.idx': 93.9, 'cons.conf.idx': -36.4, 'euribor3m': 4.85,
     'nr.employed': 5191.0},
    {'age': 45, 'job': 'management', 'marital': 'married', 'education': 'university.degree',
     'default': 'no', 'housing': 'no', 'loan': 'no', 'contact': 'cellular', 'month': 'oct',
     'day_of_week': 'thu', 'campaign': 1, 'pdays': 6, 'previous': 2, 'poutcome': 'success',
     'emp.var.rate': -1.8, 'cons.price.idx': 92.9, 'cons.conf.idx': -45.0, 'euribor3m': 1.3,
     'nr.employed': 5099.1},
])
for _, row in examples.iterrows():
    out = score(bundle, row.to_dict())
    print(f"  age {row['age']:>2} {row['job']:<12} -> {out['probability']:.3f} "
          f"({out['decision']})")
print('Smoke check passed')
