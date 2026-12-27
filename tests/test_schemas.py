'''Schema limits must match the ranges in config.toml and the training data.'''

import pytest

from app.schemas import ClientFeatures
from src.config import load_config


@pytest.fixture(scope='module')
def properties():
    return ClientFeatures.model_json_schema()['properties']


@pytest.mark.parametrize('field,key', [('age', 'age'), ('campaign', 'campaign'),
                                       ('pdays', 'pdays'), ('previous', 'previous')])
def test_integer_limits_match_config(field, key, properties):
    ranges = load_config()['ranges']
    assert properties[field]['minimum'] == ranges[f'{key}_min']
    assert properties[field]['maximum'] == ranges[f'{key}_max']


def test_every_feature_is_required():
    # the JSON schema lists the training column names, aliases included
    required = set(ClientFeatures.model_json_schema()['required'])
    cfg = load_config()
    expected = set(cfg['features']['numeric']) | set(cfg['features']['categorical'])
    assert required == expected


def test_categorical_fields_are_closed_lists(properties):
    for field in ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact',
                  'month', 'day_of_week', 'poutcome']:
        assert 'enum' in properties[field]
