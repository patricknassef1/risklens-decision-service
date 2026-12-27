# SCOPING.md - RiskLens: Deployed ML Decision Service

Written before any modelling, as the brief requires.

## 1. The decision this service supports

A retail bank's outbound telemarketing team has a list of clients it could call about a term deposit.
Calls cost money and the team has limited hours, so the question is: **which clients should be called
first?** The service returns a probability that the client subscribes and a recommended action
(call or skip), and the team works the list from the top.

It is decision support, not an automated decision: no client is refused a product, and a human
decides the calling list. Nothing here scores a person's creditworthiness or eligibility.

## 2. Dataset

| Item | Value |
|---|---|
| Name | Bank Marketing (with social and economic context), UCI Machine Learning Repository, id 222 |
| Source | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| File used | `bank-additional/bank-additional-full.csv`, semicolon separated |
| Rows | 41,188 (one row per client contact) |
| Features | 20, of which 19 are usable after the leakage drop below |
| Target | `y`: did the client subscribe a term deposit (`yes` / `no`), binary |
| Class balance | about 11% `yes`, so accuracy is useless here; PR-AUC and recall at a fixed precision matter |
| Licence | publicly available for research, citation requested: Moro, Cortez and Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems |
| Personal identifiers | none: age in years, job category, marital status, education band, no names, no account numbers, no contact details |

**Leakage drop:** `duration` (length of the last call in seconds) is removed. The dataset's own
documentation says it is only known after the call and that it strongly determines the target, so
keeping it would make the model look excellent and be useless in production.

That leaves 19 features: age, job, marital, education, default, housing, loan, contact, month,
day_of_week, campaign, pdays, previous, poutcome, emp.var.rate, cons.price.idx, cons.conf.idx,
euribor3m, nr.employed.

## 3. The cost of a wrong decision

Both numbers are stated in `config.toml` and are assumptions, not measured prices:

- **A call costs 5 units** of agent time (a few minutes of a trained agent).
- **A missed subscriber costs 40 units** of expected margin over the term deposit's life.
- A call to someone who would have subscribed anyway is not wasted in this framing: the cost of a
  call is the same whether the client says yes or no, and a true positive still earns the margin.

So the expected cost of a decision rule is:

```
cost = 5 * (number of calls) + 40 * (number of missed subscribers)
```

The threshold is chosen to minimise that cost on **out-of-fold predictions from the training data
only**, sweeping thresholds from 0.01 to 0.99, before the test set is touched. The test set is used
once, to report precision, recall, error counts and total cost at 0.5 and at the chosen threshold.

## 4. Model-selection rule (written before any result is seen)

Compare three pipelines on the same 5-fold stratified cross-validation folds on the training split,
scoring PR-AUC (average precision), because the positive class is 11%:

1. `dummy`: DummyClassifier(strategy="prior"), the floor.
2. `logreg`: StandardScaler + OneHotEncoder inside a Pipeline, then LogisticRegression.
3. `hist_gb`: OneHotEncoder + HistGradientBoostingClassifier.

**Rule:** keep the simpler model unless the more complex one's mean PR-AUC is higher by more than
one standard deviation of the simpler model's fold scores. Order of simplicity: dummy < logreg <
hist_gb. The chosen model must also beat the dummy's mean PR-AUC, or the result is reported as it is
and nothing is deployed.

This rule is not edited after cross-validation has been run.

## 5. What the service returns

`POST /predict` takes the 19 features with the types and bounds from the training data, rejects
anything else, and returns:

```json
{"probability": 0.31, "decision": "call", "threshold": 0.19}
```

The probability is the model's estimate, the decision is the rule at the chosen threshold, and the
threshold is returned so a user can see why the decision came out that way.

## 6. What is out of scope

- No personal identifiers, no credit scoring, no eligibility decisions.
- The data is from 2008-2013 Portuguese retail banking; the drift script exists because a model
  trained then should not be trusted silently today.
- The cost numbers are illustrative, not the bank's real costs.
- Public deployment needs a hosting account; if one is not available the README says so instead of
  claiming a live link.
