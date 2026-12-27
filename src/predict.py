'''Load the saved decision model and score one client.'''

from pathlib import Path

import joblib
import pandas as pd

from src.config import load_config


def load_bundle(path: str | Path | None = None) -> dict:
    '''Load the saved bundle, or fail with a message that says what to run.'''
    cfg = load_config()
    path = Path(path or cfg['paths']['model'])
    if not path.exists():
        raise FileNotFoundError(f'Model not found: {path}. Run python -m src.train first.')
    return joblib.load(path)


def score(bundle: dict, payload: dict) -> dict:
    '''Return the probability, the threshold and the decision for one client.'''
    row = pd.DataFrame([payload])[bundle['features']]
    probability = float(bundle['model'].predict_proba(row)[0][1])
    threshold = float(bundle['threshold'])
    return {'probability': probability, 'threshold': threshold,
            'decision': 'call' if probability >= threshold else 'skip'}
