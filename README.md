# RiskLens Decision Service

RiskLens is a binary decision-support prototype for prioritising bank marketing calls. It estimates term-deposit subscription probability and applies an illustrative cost-based threshold. A human makes the final decision.

## Demo

Run `streamlit run streamlit_app.py` from the project root after installing the dependencies. The form loads the included trained model and shows a probability and a call/skip recommendation.

## Data and reproduction

The [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) is used for training. Cite Moro, Cortez and Rita (2014). Download `bank-additional-full.csv` from the bank-additional archive and place it in `data/`. The raw data is not included here. The post-call duration feature is excluded.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m pytest -q
python -m monitoring.drift_check
python -m uvicorn app.main:app --port 8000
```

On Windows activate `.venv\Scripts\Activate.ps1`. The API exposes `/health`, `/predict` and `/docs`. The test suite skips dataset-dependent checks until the data is downloaded.

## Results

The model selection compared a prior baseline, logistic regression and histogram gradient boosting on shared stratified folds. The chosen model reached mean PR-AUC 0.4638 versus 0.1127 for the baseline. The selected threshold was 0.14. See [metrics](reports/metrics.json) and [model defense](MODEL_DEFENSE.md).

## Container

```bash
docker build -t risklens-service .
docker run --rm -p 8000:8000 risklens-service
```

The hosted container check passed. See Published evidence. See [monitoring](MONITORING.md) for drift checks and the retraining checklist. The cost assumptions are illustrative, and the historical data limits generalisation.

## Published evidence

- [Public repository](https://github.com/patricknassef1/risklens-decision-service)
- [Live Streamlit demo](https://risklens-decision-service.streamlit.app/)
- [Successful container build and health check](https://github.com/patricknassef1/risklens-decision-service/actions/runs/52143311604)

The live demo returned a 4.8% probability and SKIP for the default example. The container check built the image and confirmed the health endpoint. A personal recorded walkthrough is still required.
