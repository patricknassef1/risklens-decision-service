# Monitoring and retraining: RiskLens

## 1. Service level

- **Latency**: a single `/predict` must answer in under a second. Measured here at about 25 ms for one
  request on one CPU, so a regression to seconds means something is wrong with the host, not the model.
- **Errors**: count 4xx and 5xx separately. A rise in 422 means callers send fields the schema rejects
  (usually a renamed or missing categorical value); a rise in 5xx means the model file or the log path.
- **Volume**: predictions per hour, and the share of `call` decisions. If the call share jumps, the
  calling team's workload changes even though the model has not.

## 2. Data level

Log every prediction as one JSON line in `logs/predictions.jsonl`:

```json
{"ts": "2026-12-16T15:48:06+00:00", "features": {"age": 35, "job": "technician", ...},
 "probability": 0.08, "threshold": 0.14, "decision": "skip"}
```

Only the model's own input features, the probability, the decision and a timestamp. No names, no
account numbers, no contact details, no IP addresses.

## 3. Model level

- **PR-AUC on a labelled holdout** of recent contacts, monthly. The test split reported 0.4952; a drop
  of more than 0.05 is the trigger to look at drift before retraining.
- **Cost of the rule**: recompute `5 * calls + 40 * missed subscribers` on the same holdout. This is
  the number the business actually feels.
- **Calibration**: compare the mean predicted probability with the observed subscription rate in each
  decile. If the model says 0.30 and the rate is 0.12, the threshold no longer means what it did.

## 4. Drift check

Run `python -m monitoring.drift_check`. It compares a 5,000-row reference sample from the training
data with a deliberately shifted current sample (`euribor3m` multiplied by 1.4) and with an unchanged
fresh sample. Rule: **DRIFT when PSI >= 0.2 or the KS p-value < 0.01**.

Observed output from `python -m monitoring.drift_check`:

```text
reference: 5000 rows from the training data
shifted:   euribor3m multiplied by 1.4
feature         status       PSI    KS p-value
age             OK         0.000        1.0000
campaign        OK         0.000        1.0000
pdays           OK         0.000        1.0000
previous        OK         0.000        1.0000
emp.var.rate    OK         0.000        1.0000
cons.price.idx  OK         0.000        1.0000
cons.conf.idx   OK         0.000        1.0000
euribor3m       DRIFT      2.379        0.0000
nr.employed     OK         0.000        1.0000

unchanged fresh sample (should be OK):
age             OK         0.003        0.9926
campaign        OK         0.002        0.9998
pdays           OK         0.000        1.0000
previous        OK         0.003        0.9972
emp.var.rate    OK         0.000        1.0000
cons.price.idx  OK         0.001        0.9945
cons.conf.idx   OK         0.002        0.9960
euribor3m       OK         0.001        1.0000
nr.employed     OK         0.001        1.0000
```

The shift is simulated. Unshifted columns in the shifted comparison are identical to the reference. The fresh comparison uses a bootstrap sample.

## 5. Retraining checklist

1. **Compare**: train the same three candidates on the same folds with the newest data, and compare
   PR-AUC and the cost of the rule against the current model on the same holdout.
2. **Log**: every retrain is an MLflow run in `risklens-decision-service` with parameters, the
   `model_type` and `stage` tags, metrics and the model artifact, so the previous version stays
   reproducible.
3. **Human review**: nobody promotes a model automatically. A reviewer reads the comparison, the drift
   report and the threshold sweep, and records the decision with the run id.
4. **Rollback**: the previous bundle is `models/risklens_model.joblib` in the last release tag. To roll
   back, restore that file and the matching `reports/metrics.json`, restart the service, and confirm
   `/health` and one `/predict` call. Because the threshold travels inside the bundle, rolling back the
   model also rolls back the decision rule.
