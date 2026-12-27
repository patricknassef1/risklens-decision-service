# Model defense

## Decision and scope
RiskLens estimates whether a bank marketing contact subscribes to a term deposit.
It recommends call or skip for human review. The dataset is historical Portuguese
bank marketing data, so performance may not transfer to another bank.

## Model choice
The same stratified five folds compare a dummy, logistic regression and histogram
gradient boosting. The prespecified rule requires a gain greater than one fold
standard deviation of the simpler model. The archived mean PR-AUC values are
0.1127, 0.4497 and 0.4638 respectively. The chosen model is hist_gb.
The post-call duration feature is excluded because it is unavailable at decision time.

## Threshold and limitations
The archived threshold is 0.14, selected from out-of-fold training scores using
illustrative costs of 5 per call and 40 per missed subscriber. On the held-out
split the archived cost is 20,355 versus 28,910 at 0.5. The costs need validation
with the bank. The test PR-AUC is 0.4952. The threshold is not a guarantee of
future performance.

## Serving and monitoring
The API validates inputs and the demo presents the same decision rule. The
prediction log and drift check support human review. The drift experiment in
MONITORING.md is simulated. Review recent labelled performance and call volume
before retraining. The [public demo](https://risklens-decision-service.streamlit.app/) returned a prediction. The [container build and health check](https://github.com/patricknassef1/risklens-decision-service/actions/runs/52143311604) passed.

## Defense prompts
Explain why duration was excluded, why PR-AUC was used, how the cost threshold
was selected, and what would trigger a review. Demonstrate the service and record
your own walkthrough after running it in your environment.
