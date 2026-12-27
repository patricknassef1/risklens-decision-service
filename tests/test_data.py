'''The loader must drop the leakage column and turn the target into 1/0.'''

import pandas as pd
import pytest

from src.data import feature_columns, load_data
from pathlib import Path
from src.config import load_config

pytestmark = pytest.mark.skipif(
    not Path(load_config()['paths']['raw_data']).exists(),
    reason='Download the UCI dataset to run the data validation tests',
)


@pytest.fixture(scope='module')
def cfg():
    return load_config()


def test_target_is_binary(cfg):
    df = load_data(cfg)
    assert set(df[cfg['data']['target']].unique()) == {0, 1}


def test_duration_is_dropped(cfg):
    df = load_data(cfg)
    assert 'duration' not in df.columns


def test_feature_columns_exist(cfg):
    df = load_data(cfg)
    for column in feature_columns(cfg):
        assert column in df.columns


def test_positive_rate_is_plausible(cfg):
    df = load_data(cfg)
    rate = df[cfg['data']['target']].mean()
    assert 0.05 < rate < 0.25

