'''Load and clean the Bank Marketing data.

The CSV is semicolon separated, the target is yes/no and `duration` is dropped: the dataset's own
documentation says it is only known after the call and that it decides the outcome.
'''

from pathlib import Path

import pandas as pd

from src.config import load_config


def load_data(cfg: dict | None = None) -> pd.DataFrame:
    '''Return the modelling table: features as they are, target as 1/0, leakage columns removed.'''
    cfg = cfg or load_config()
    path = Path(cfg['paths']['raw_data'])
    if not path.exists():
        raise FileNotFoundError(
            f'{path} is missing. Download the UCI Bank Marketing dataset and put '
            f'bank-additional-full.csv in data/ (see README).'
        )
    df = pd.read_csv(path, sep=';')
    df = df.drop(columns=[c for c in cfg['data']['drop_columns'] if c in df.columns])
    target = cfg['data']['target']
    df[target] = (df[target].astype(str).str.strip() == cfg['data']['positive_label']).astype(int)
    return df


def feature_columns(cfg: dict) -> list:
    '''Feature names in the training order: numeric first, then categorical.'''
    f = cfg['features']
    return f['numeric'] + f['categorical']
