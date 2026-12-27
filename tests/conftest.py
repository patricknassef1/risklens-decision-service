'''Fixtures: the API runs on a tiny model trained in a temporary folder, never the real model file.'''

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.main import app
from src.config import load_config
from src.data import feature_columns

NUMERIC = ['age', 'campaign', 'pdays', 'previous', 'emp.var.rate', 'cons.price.idx',
           'cons.conf.idx', 'euribor3m', 'nr.employed']
CATEGORICAL = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact',
               'month', 'day_of_week', 'poutcome']


def make_tiny_frame(n_rows: int = 400, seed: int = 0) -> pd.DataFrame:
    '''A small table with the same columns as the real data, so the pipeline can be fitted fast.'''
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'age': rng.integers(17, 99, n_rows),
        'campaign': rng.integers(1, 57, n_rows),
        'pdays': rng.integers(0, 1000, n_rows),
        'previous': rng.integers(0, 8, n_rows),
        'emp.var.rate': rng.uniform(-3.4, 1.4, n_rows),
        'cons.price.idx': rng.uniform(92.2, 94.8, n_rows),
        'cons.conf.idx': rng.uniform(-50.8, -26.9, n_rows),
        'euribor3m': rng.uniform(0.6, 5.1, n_rows),
        'nr.employed': rng.uniform(4963.6, 5228.1, n_rows),
        'job': rng.choice(['admin.', 'technician', 'blue-collar', 'retired'], n_rows),
        'marital': rng.choice(['married', 'single', 'divorced'], n_rows),
        'education': rng.choice(['high.school', 'university.degree', 'basic.9y'], n_rows),
        'default': rng.choice(['no', 'unknown', 'yes'], n_rows),
        'housing': rng.choice(['no', 'unknown', 'yes'], n_rows),
        'loan': rng.choice(['no', 'unknown', 'yes'], n_rows),
        'contact': rng.choice(['cellular', 'telephone'], n_rows),
        'month': rng.choice(['may', 'jun', 'jul', 'aug'], n_rows),
        'day_of_week': rng.choice(['mon', 'tue', 'wed', 'thu', 'fri'], n_rows),
        'poutcome': rng.choice(['nonexistent', 'failure', 'success'], n_rows),
    })
    df['y'] = ((df['previous'] > 2) | (df['poutcome'] == 'success')).astype(int)
    return df


@pytest.fixture
def client(tmp_path, monkeypatch):
    '''A TestClient whose app loads a tiny model and writes its log into a temp folder.'''
    df = make_tiny_frame()
    pipeline = Pipeline([('scale', StandardScaler()),
                         ('model', LogisticRegression(max_iter=200))])
    # the tiny model only needs the numeric columns to be fit-able
    pipeline.fit(df[NUMERIC], df['y'])
    model_path = tmp_path / 'tiny.joblib'
    joblib.dump({'model': pipeline, 'threshold': 0.2, 'features': NUMERIC,
                 'chosen_model': 'tiny', 'costs': load_config()['costs']}, model_path)
    monkeypatch.setenv('RISKLENS_MODEL_PATH', str(model_path))
    monkeypatch.setenv('RISKLENS_LOG_PATH', str(tmp_path / 'predictions.jsonl'))
    with TestClient(app) as test_client:
        yield test_client
