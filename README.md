# Customer Churn Analytics

**End-to-end churn analysis: EDA, modelling, calibration, and the business decision that follows**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why this exists

Most churn portfolio projects stop at "0.84 AUC" and call it finished.

That number tells an operator nothing they can act on. Who do we contact? At what
score? Is the campaign worth running at all? A model can have excellent AUC and
still lose money.

## Approach

So this one carries through to the decision.

**Calibration.** A model that ranks well can still be badly calibrated. If it says
70% and the true rate is 40%, every expected-value calculation built on it is
wrong. Isotonic and Platt are both fitted and compared against the uncalibrated
model on Brier score — because isotonic is more flexible but needs data, and on a
small validation set it overfits and makes calibration *worse*. Comparing is the
only way to know.

**The threshold is an economic decision, not 0.5.** The default threshold is a
statistical artefact of the loss function. The right one depends on what a
retention offer costs and what a retained customer is worth:

```
value(true positive)  = customer_value × offer_success_rate − offer_cost
value(false positive) = −offer_cost
```

`optimal_threshold()` sweeps every candidate and maximises net value. On an
imbalanced churn problem the answer is usually far below 0.5, because missing a
churner costs much more than a wasted offer.

**The baseline is doing nothing.** `expected_value()` reports whether the campaign
beats not running it — which is the real comparison, not a majority-class
classifier.

## Design notes

- **Three-way split, not two.** Calibration is fitted on validation;
  reusing test for that would leak and inflate the reported Brier score.
- **Imputation lives inside the `Pipeline`**, so it is fitted per fold. Fitting
  an imputer on the full dataset before splitting leaks test-set statistics.
- **`build_preprocessor` takes the feature frame, not the full dataset.** Passing
  the full frame bakes the target and the ID column into the transformer's
  expected schema and then fails at fit time — a footgun removed by the
  signature.
- **The synthetic generator is deliberately not trivially separable.** Churn
  depends on an *interaction* (short tenure **and** month-to-month contract),
  there is irreducible noise, and some columns are pure distractors. A dataset
  where one feature gives away the answer teaches nothing.
- **`cv="prefit"` is deprecated in scikit-learn 1.6 and removed in 1.8.** Both
  spellings are supported so the repo works across the versions CI runs.

## Installation

```bash
git clone https://github.com/shehan2020/customer-churn-analytics.git
cd customer-churn-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Full walkthrough:

```python
from src.data import generate, split
from src.pipeline import (build_model, calibrate, optimal_threshold,
                          expected_value, feature_importance, Economics)

frame = generate(5000)
x_train, x_valid, x_test, y_train, y_valid, y_test = split(frame)

model = build_model(x_train, algorithm="gradient_boosting")
model.fit(x_train, y_train)
probabilities = model.predict_proba(x_test)[:, 1]

calibration = calibrate(model, x_valid, y_valid)
print("best calibrator:", calibration["best"])

economics = Economics(offer_cost=25, customer_value=400, offer_success_rate=0.30)
decision = optimal_threshold(y_test, probabilities, economics)
print(decision["best_threshold"], decision["uplift_vs_default"])

print(expected_value(y_test, probabilities, decision["best_threshold"]))
print(feature_importance(model, top=10))
```

## Layout

```
customer-churn-analytics/
├── src/
│   ├── pipeline.py     model, calibration, threshold economics
│   └── data.py         synthetic generator with interaction effects
├── tests/
├── examples/
└── requirements.txt
```

## Author

**Md Sazzad Hossain Shehan**
[GitHub](https://github.com/shehan2020) · [LinkedIn](https://www.linkedin.com/in/md-sazzad-hossain-shehan)

## License

MIT — see [LICENSE](LICENSE).
