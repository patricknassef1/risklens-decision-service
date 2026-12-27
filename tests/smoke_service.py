"""Run the real saved model through a local HTTP service and record results."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PAYLOAD = {
    'age': 35, 'job': 'technician', 'marital': 'married', 'education': 'high.school',
    'default': 'no', 'housing': 'yes', 'loan': 'no', 'contact': 'cellular', 'month': 'may',
    'day_of_week': 'mon', 'campaign': 2, 'pdays': 999, 'previous': 1, 'poutcome': 'nonexistent',
    'emp.var.rate': 1.1, 'cons.price.idx': 93.9, 'cons.conf.idx': -36.4,
    'euribor3m': 4.85, 'nr.employed': 5191.0,
}
BASE = 'http://127.0.0.1:8765'


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(BASE + path, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def main():
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, RISKLENS_LOG_PATH=str(Path(temp) / 'predictions.jsonl'))
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app.main:app',
                                    '--host', '127.0.0.1', '--port', '8765'], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError('Service exited before startup')
                try:
                    health = request('/health')
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.5)
            else:
                raise RuntimeError('Service did not start')
            prediction = request('/predict', PAYLOAD)
            invalid = request('/predict', {**PAYLOAD, 'age': 10})
            assert health[0] == 200 and prediction[0] == 200 and invalid[0] == 422
            evidence = {'health': health, 'prediction': prediction,
                        'invalid_age_status': invalid[0],
                        'prediction_logged': (Path(temp) / 'predictions.jsonl').exists()}
            Path('docs/service-smoke.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
            print(json.dumps(evidence, indent=2))
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
