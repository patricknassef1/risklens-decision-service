'''Model sanity tests on a small frame: probability range, decision rule, no crash on new values.'''

import pytest

from src.predict import score
from tests.conftest import make_tiny_frame
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 'cons.price.idx',
           'cons.conf.idx', 'euribor3m', 'nr.employed']


@pytest.fixture(scope='module')
def bundle():
    df = make_tiny_frame()
    pipeline = Pipeline([('scale', StandardScaler()), ('model', LogisticRegression(max_iter=200))])
    pipeline.fit(df[NUMERIC], df['y'])
    return {'model': pipeline, 'threshold': 0.3, 'features': NUMERIC, 'chosen_model': 'tiny'}


def test_probability_is_in_range(bundle):
    out = score(bundle, {'age': 40, 'campaign': 2, 'pdays': 999, 'previous': 1,
                         'emp.var.rate': 1.1, 'cons.price.idx': 93.9, 'cons.conf.idx': -36.4,
                         'euribor3m': 4.8, 'nr.employed': 5191.0})
    assert 0.0 <= out['probability'] <= 1.0


def test_decision_matches_threshold(bundle):
    out = score(bundle, {'age': 70, 'campaign': 1, 'pdays': 0, 'previous': 5,
                         'emp.var.rate': -1.0, 'cons.price.idx': 93.0, 'cons.conf.idx': -40.0,
                         'euribor3m': 1.5, 'nr.employed': 5000.0})
    assert out['decision'] == ('call' if out['probability'] >= 0.3 else 'skip')


def test_threshold_is_reported(bundle):
    out = score(bundle, {'age': 30, 'campaign': 3, 'pdays': 6, 'previous': 0,
                         'emp.var.rate': 0.0, 'cons.price.idx': 94.0, 'cons.conf.idx': -30.0,
                         'euribor3m': 2.0, 'nr.employed': 5100.0})
    assert out['threshold'] == 0.3

def test_probability_rows_sum_to_one(bundle):
    import numpy as np
    frame = make_tiny_frame()[bundle['features']].iloc[:10]
    probabilities = bundle['model'].predict_proba(frame)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_saved_model_outperforms_dummy_on_holdout():
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import train_test_split
    from src.config import load_config
    from src.data import load_data
    from src.predict import load_bundle

    cfg = load_config()
    if not Path(cfg['paths']['raw_data']).exists() or not Path(cfg['paths']['model']).exists():
        pytest.skip('Download the dataset and train the real model first')
    data = load_data(cfg)
    target = cfg['data']['target']
    X, y = data.drop(columns=[target]), data[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg['data']['test_size'],
        random_state=cfg['data']['seed'], stratify=y)
    saved = load_bundle()
    features = saved['features']
    dummy = DummyClassifier(strategy='prior').fit(Xtr[features], ytr)
    prob = saved['model'].predict_proba(Xte[features])
    assert np.allclose(prob.sum(axis=1), 1.0)
    assert average_precision_score(yte, prob[:, 1]) > average_precision_score(
        yte, dummy.predict_proba(Xte[features])[:, 1])
