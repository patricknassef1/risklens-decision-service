'''FastAPI decision service for RiskLens.

The model bundle is loaded once at start-up and kept in app.state. Every prediction is appended to a
JSON line log with only the input features, the probability, the decision and a timestamp.
'''

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request

from app.schemas import ClientFeatures, DecisionResponse
from src.config import load_config
from src.predict import load_bundle, score


@asynccontextmanager
async def lifespan(app: FastAPI):
    '''Load the model once, before the first request is served.'''
    cfg = load_config()
    path = os.environ.get('RISKLENS_MODEL_PATH', cfg['paths']['model'])
    app.state.bundle = load_bundle(path)
    app.state.log_path = Path(os.environ.get('RISKLENS_LOG_PATH', cfg['paths']['prediction_log']))
    app.state.log_path.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title='RiskLens decision service', version='0.1.0', lifespan=lifespan)


@app.get('/health')
def health() -> dict:
    '''200 once the model is loaded.'''
    return {'status': 'ok'}


@app.post('/predict', response_model=DecisionResponse)
def predict(client: ClientFeatures, request: Request) -> DecisionResponse:
    '''Score one client and log the decision as one JSON line.'''
    payload = {k: v for k, v in client.model_dump(by_alias=True).items()}
    result = score(request.app.state.bundle, payload)
    line = {'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'features': payload, 'probability': result['probability'],
            'threshold': result['threshold'], 'decision': result['decision']}
    with open(request.app.state.log_path, 'a') as f:
        f.write(json.dumps(line) + '\n')
    return DecisionResponse(**result)
