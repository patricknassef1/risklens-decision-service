'''Train, compare, threshold and save the RiskLens decision model.

Order of work, all decided before any result was seen (SCOPING.md sections 3 and 4):
1. Split first: 20% of the rows are held out and never touched again until the final report.
2. Compare a dummy, a logistic regression and a gradient-boosted model on the same 5 stratified folds,
   scoring average precision (PR-AUC) because only 11% of clients subscribe.
3. Apply the selection rule: keep the simpler model unless the complex one's mean PR-AUC is higher by
   more than one standard deviation of the simpler model's fold scores.
4. Choose the decision threshold that minimises the cost defined in config.toml, using out-of-fold
   predictions from the training rows only.
5. Score the test split once, at 0.5 and at the chosen threshold.
'''

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_tracking_uri
from src.data import feature_columns, load_data

SIMPLICITY_ORDER = ['dummy', 'logreg', 'hist_gb']   # simplest first


def build_models(cfg: dict) -> dict:
    '''The three candidate pipelines, each with its preprocessing inside the pipeline.'''
    f = cfg['features']
    num, cat = f['numeric'], f['categorical']
    prep_scaled = ColumnTransformer([
        ('num', StandardScaler(), num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ])
    prep_tree = ColumnTransformer([
        ('num', 'passthrough', num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ])
    lg, gb = cfg['models']['logreg'], cfg['models']['hist_gb']
    return {
        'dummy': Pipeline([('prep', prep_scaled),
                           ('model', DummyClassifier(strategy='prior'))]),
        'logreg': Pipeline([('prep', prep_scaled),
                            ('model', LogisticRegression(max_iter=lg['max_iter'], C=lg['C']))]),
        'hist_gb': Pipeline([('prep', prep_tree),
                             ('model', HistGradientBoostingClassifier(
                                 max_depth=gb['max_depth'], learning_rate=gb['learning_rate'],
                                 max_iter=gb['max_iter'], random_state=gb['random_state']))]),
    }


def select_model(scores: dict) -> tuple:
    '''The selection rule: simplest model, unless a complex one wins by more than one fold std.'''
    best_name, best_mean = SIMPLICITY_ORDER[0], scores[SIMPLICITY_ORDER[0]]['mean']
    for name in SIMPLICITY_ORDER[1:]:
        current = scores[name]['mean']
        threshold = best_mean + scores[best_name]['std']
        if current > threshold:
            best_name, best_mean = name, current
    return best_name, best_mean


def cost_of(y_true, y_prob, threshold: float, call_cost: float, missed_cost: float) -> float:
    '''Total cost: every predicted call costs call_cost, every missed subscriber costs missed_cost.'''
    pred = (y_prob >= threshold).astype(int)
    calls = int(pred.sum())
    missed = int(((y_true == 1) & (pred == 0)).sum())
    return call_cost * calls + missed_cost * missed


def best_threshold(y_true, y_prob, cfg: dict) -> tuple:
    '''Sweep the grid in config.toml and return the cheapest threshold and its cost.'''
    c = cfg['costs']
    grid = np.linspace(c['threshold_grid_start'], c['threshold_grid_stop'],
                       c['threshold_grid_steps'])
    costs = [cost_of(y_true, y_prob, t, c['call_cost'], c['missed_subscriber_cost']) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def report_at(y_true, y_prob, threshold: float, cfg: dict) -> dict:
    '''Precision, recall, error counts and total cost for one threshold.'''
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        'threshold': float(threshold),
        'precision': float(precision_score(y_true, pred, zero_division=0)),
        'recall': float(recall_score(y_true, pred, zero_division=0)),
        'true_positives': int(tp), 'false_positives': int(fp),
        'false_negatives': int(fn), 'true_negatives': int(tn),
        'calls': int(pred.sum()),
        'total_cost': float(cost_of(y_true, y_prob, threshold,
                                    cfg['costs']['call_cost'],
                                    cfg['costs']['missed_subscriber_cost'])),
    }


def log_run(name, params, metrics, pipeline=None, tags=None):
    '''Log one MLflow run and return its id.'''
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags or {'model_type': name})
        mlflow.log_metrics(metrics)
        if pipeline is not None:
            try:      # mlflow 3.x renamed artifact_path and needs a serialization choice
                mlflow.sklearn.log_model(pipeline, name='model',
                                         serialization_format='cloudpickle')
            except TypeError:   # mlflow 2.x
                mlflow.sklearn.log_model(pipeline, artifact_path='model')
        return run.info.run_id


def main() -> None:
    cfg = load_config()
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg))
    mlflow.set_experiment(cfg['mlflow']['experiment_name'])

    df = load_data(cfg)
    cols = feature_columns(cfg)
    X, y = df[cols], df[cfg['data']['target']]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg['data']['test_size'], random_state=cfg['data']['seed'], stratify=y)
    print(f'rows: {len(df)} | train {len(X_train)} | test {len(X_test)} | '
          f'positive rate {y.mean():.3f}')

    cv = StratifiedKFold(n_splits=cfg['cv']['n_splits'], shuffle=cfg['cv']['shuffle'],
                         random_state=cfg['cv']['random_state'])
    models = build_models(cfg)
    scores = {}
    for name, pipeline in models.items():
        res = cross_validate(pipeline, X_train, y_train, cv=cv,
                             scoring={'pr_auc': 'average_precision', 'roc_auc': 'roc_auc'},
                             n_jobs=1)
        scores[name] = {'mean': float(res['test_pr_auc'].mean()),
                        'std': float(res['test_pr_auc'].std()),
                        'roc_auc_mean': float(res['test_roc_auc'].mean())}
        print(f'{name}: PR-AUC {scores[name]["mean"]:.4f} (+/- {scores[name]["std"]:.4f}), '
              f'ROC-AUC {scores[name]["roc_auc_mean"]:.4f}')
        log_run(f'cv_{name}', {'model': name, 'cv_folds': cfg['cv']['n_splits']},
                {'pr_auc_mean': scores[name]['mean'], 'pr_auc_std': scores[name]['std'],
                 'roc_auc_mean': scores[name]['roc_auc_mean']},
                pipeline=pipeline, tags={'model_type': name, 'stage': 'cross_validation'})

    chosen, chosen_mean = select_model(scores)
    baseline_mean = scores['dummy']['mean']
    print(f'selection rule -> {chosen} (PR-AUC {chosen_mean:.4f} against the dummy {baseline_mean:.4f})')

    # out-of-fold probabilities on the training rows only, then the cheapest threshold
    oof = cross_val_predict(models[chosen], X_train, y_train, cv=cv, method='predict_proba',
                            n_jobs=1)[:, 1]
    threshold, oof_cost = best_threshold(y_train.to_numpy(), oof, cfg)
    print(f'chosen threshold {threshold:.2f} with out-of-fold cost {oof_cost:.0f}')
    log_run('threshold_sweep', {'model': chosen, 'grid_steps': cfg['costs']['threshold_grid_steps'],
                                'call_cost': cfg['costs']['call_cost'],
                                'missed_cost': cfg['costs']['missed_subscriber_cost']},
            {'chosen_threshold': threshold, 'oof_total_cost': oof_cost},
            tags={'model_type': chosen, 'stage': 'threshold'})

    final = models[chosen]
    final.fit(X_train, y_train)
    test_prob = final.predict_proba(X_test)[:, 1]
    at_half = report_at(y_test.to_numpy(), test_prob, 0.5, cfg)
    at_chosen = report_at(y_test.to_numpy(), test_prob, threshold, cfg)
    print('test at 0.50:', at_half)
    print(f'test at {threshold:.2f}:', at_chosen)

    run_id = log_run('final_model', {'model': chosen, 'threshold': threshold,
                                     'test_size': cfg['data']['test_size']},
                     {'test_pr_auc': float(average_precision_score(y_test, test_prob)),
                      'test_cost_at_half': at_half['total_cost'],
                      'test_cost_at_threshold': at_chosen['total_cost']},
                     pipeline=final,
                     tags={'model_type': chosen, 'stage': 'final'})

    metrics = {
        'rows': int(len(df)), 'train_rows': int(len(X_train)), 'test_rows': int(len(X_test)),
        'positive_rate': float(y.mean()),
        'cv': scores, 'chosen_model': chosen,
        'selection_rule': 'simplest model unless a complex one beats it by more than one fold std',
        'threshold': threshold, 'oof_cost_at_threshold': oof_cost,
        'test': {'pr_auc': float(average_precision_score(y_test, test_prob)),
                 'at_0.5': at_half, 'at_threshold': at_chosen},
        'final_run_id': run_id,
    }
    Path(cfg['paths']['metrics']).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg['paths']['metrics'], 'w') as f:
        json.dump(metrics, f, indent=2)

    Path(cfg['paths']['model']).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': final, 'threshold': threshold, 'features': cols,
                 'chosen_model': chosen, 'costs': cfg['costs']}, cfg['paths']['model'])
    print(f'saved {cfg["paths"]["model"]} and {cfg["paths"]["metrics"]}')


if __name__ == '__main__':
    main()
