'''API tests: health, a valid decision, invalid requests and the prediction log.'''

import json

import pytest

VALID = {
    'age': 35, 'job': 'technician', 'marital': 'married', 'education': 'high.school',
    'default': 'no', 'housing': 'yes', 'loan': 'no', 'contact': 'cellular', 'month': 'may',
    'day_of_week': 'mon', 'campaign': 2, 'pdays': 999, 'previous': 1, 'poutcome': 'nonexistent',
    'emp.var.rate': 1.1, 'cons.price.idx': 93.9, 'cons.conf.idx': -36.4, 'euribor3m': 4.85,
    'nr.employed': 5191.0,
}


def test_health(client):
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}


def test_predict_valid(client):
    response = client.post('/predict', json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {'probability', 'threshold', 'decision'}
    assert 0.0 <= body['probability'] <= 1.0
    assert body['decision'] in {'call', 'skip'}


def test_decision_follows_the_threshold(client):
    body = client.post('/predict', json=VALID).json()
    expected = 'call' if body['probability'] >= body['threshold'] else 'skip'
    assert body['decision'] == expected


def test_prediction_is_logged(client, tmp_path):
    client.post('/predict', json=VALID)
    log = (tmp_path / 'predictions.jsonl').read_text().strip().split('\n')
    line = json.loads(log[-1])
    assert line['decision'] in {'call', 'skip'}
    assert 0.0 <= line['probability'] <= 1.0
    assert line['features']['age'] == VALID['age']
    assert 'name' not in json.dumps(line).lower()   # no personal data in the log


@pytest.mark.parametrize('payload,field', [
    ({**VALID, 'age': 10}, 'age'),                 # below the lower bound
    ({**VALID, 'campaign': 100}, 'campaign'),      # above the upper bound
    ({**VALID, 'job': 'astronaut'}, 'job'),        # not one of the allowed categories
    ({**VALID, 'euribor3m': 'high'}, 'euribor3m'),  # wrong type: a word instead of a number
])
def test_invalid_values_return_422_with_the_field(client, payload, field):
    response = client.post('/predict', json=payload)
    assert response.status_code == 422
    assert field in [e['loc'][-1] for e in response.json()['detail']]


def test_extra_field_rejected(client):
    response = client.post('/predict', json={**VALID, 'salary': 5000})
    assert response.status_code == 422
    assert 'salary' in [e['loc'][-1] for e in response.json()['detail']]


def test_missing_field_rejected(client):
    payload = {k: v for k, v in VALID.items() if k != 'poutcome'}
    response = client.post('/predict', json=payload)
    assert response.status_code == 422
    assert 'poutcome' in [e['loc'][-1] for e in response.json()['detail']]
