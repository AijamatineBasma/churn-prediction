# Customer Churn Prediction — Telecom

End-to-end machine learning project that predicts which telecom customers are likely to cancel their subscription, so that a retention team can act before they leave. It covers data cleaning, exploratory analysis, model comparison, decision-threshold selection, model interpretation and a reusable prediction script.

**Highlights**

- Logistic regression reaches a **ROC-AUC of 0.84** (5-fold cross-validated: 0.845 ± 0.013), ahead of a random forest (0.826 ± 0.014).
- With a tuned decision threshold, the model **catches 75% of the customers who leave** (282 of 374 in the test set), with about one alert in two correct.
- Data issues were investigated before being corrected (hidden blank values, redundant categories), and every modelling choice is justified in the notebook.

---

## 1. Business problem

Acquiring a new customer costs far more than retaining an existing one. If the company can identify customers at risk of leaving, it can offer them a targeted retention action. The task is therefore a **binary classification**: given a customer's profile, estimate the probability that they churn.

## 2. Dataset

IBM *Telco Customer Churn* sample dataset ([Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).

| | |
|---|---|
| Customers | 7,043 |
| Features | 20 (demographics, services subscribed, contract, billing) |
| Target | `Churn` (Yes/No) |
| Class balance | 26.5% churn, 73.5% stay |

The raw data is not redistributed in this repository. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in `data/`.

## 3. Methodology

1. **Cleaning.** `TotalCharges` was stored as text because of 11 blank values; all belong to customers with `tenure = 0` (not yet billed), so they were set to 0 rather than imputed. The categories `No internet service` and `No phone service` were verified to be fully redundant with `InternetService` and `PhoneService` before being merged with `No`. The identifier column was removed.
2. **Exploratory analysis.** Churn rate by contract type, tenure and monthly charges, and a ranking of categorical features by how much they separate churners.
3. **Preprocessing.** One-hot encoding, stratified 80/20 train/test split (the churn rate is identical in both parts).
4. **Modelling.** Logistic regression, logistic regression with class weighting, and a random forest. Scaling is part of a scikit-learn `Pipeline` so that it is fitted on training data only (no data leakage).
5. **Evaluation.** Precision, recall, F1 and ROC-AUC on the churn class, plus 5-fold stratified cross-validation. Accuracy alone is misleading here: a model that always predicts "stays" scores 73.5%.
6. **Threshold selection.** The decision threshold was lowered from 0.5 to 0.3 to favour recall, since losing a customer is assumed to cost more than a retention offer.
7. **Interpretation.** Standardised logistic regression coefficients.

## 4. Results

### Model comparison (test set, 1,409 customers, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.807 | 0.659 | 0.564 | 0.608 | 0.842 |
| Logistic regression (balanced) | 0.739 | 0.505 | 0.781 | 0.613 | 0.841 |
| Random forest | 0.791 | 0.633 | 0.508 | 0.564 | 0.830 |

Precision, recall and F1 refer to the churn class. The simpler logistic regression performs at least as well as the random forest, which suggests that the relationships between features and churn are mostly additive. Class weighting and threshold tuning both trade precision for recall; they achieve a similar effect.

### Final model: logistic regression, threshold 0.3

| Metric (churn class) | Value |
|---|---|
| Precision | 0.52 |
| Recall | 0.75 |
| F1 | 0.62 |
| ROC-AUC | 0.842 |

On the test set: **282 of 374 churners caught, 92 missed, 261 false alarms.**

![Precision / recall trade-off](images/threshold_tradeoff.png)

![Confusion matrix](images/confusion_matrix.png)

## 5. Key findings

![Exploratory analysis](images/eda_overview.png)

- **Contract type is the strongest signal.** Churn rate is 42.7% for month-to-month contracts, 11.3% for one-year and 2.8% for two-year contracts; month-to-month customers account for most departures.
- **Departures concentrate among new customers**: the median tenure of churners is about 10 months, against about 38 for customers who stay.
- **Fiber optic service, electronic-check payment and paperless billing** are associated with higher churn; **online security, tech support and longer contracts** with lower churn.
- **Gender has no measurable effect.**

![Model coefficients](images/coefficients.png)

The coefficients confirm these patterns. `tenure`, `MonthlyCharges` and `TotalCharges` are strongly correlated, so their individual coefficients should not be read in isolation. All findings are **associations**, not causal effects.

## 6. Limitations

- The data lacks several likely drivers of churn (competitor offers, relocation, service quality), which caps achievable performance.
- The decision threshold was chosen on the test set, making the final evaluation slightly optimistic; a separate validation set would be stricter. The real costs of a retention offer and of a lost customer are unknown, so 0.3 is a reasoned assumption, not an optimum.
- This is a public sample dataset with no time dimension. The model has not been validated on real operational data and comes with no monitoring or retraining pipeline.

## 7. Repository structure

```
.
├── churn_prediction.ipynb    # full analysis: cleaning, EDA, modelling, evaluation
├── predict.py                # scores one customer with the saved model
├── example_customer.json     # sample input for predict.py
├── models/
│   └── churn_model.joblib    # trained pipeline (generated by the notebook)
├── images/                   # figures used in this README
├── data/                     # place the Kaggle CSV here (not tracked)
└── requirements.txt
```

## 8. How to run

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
```

1. Download the dataset from Kaggle and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/`.
2. Run `churn_prediction.ipynb` from top to bottom (**Run all**). It regenerates `models/churn_model.joblib`. It also works on Google Colab: upload the CSV to `/content/` and run all cells.

### Scoring a new customer

```bash
python predict.py example_customer.json
```

```
Churn probability : 75.1%
Decision threshold: 0.3
Decision          : AT RISK - contact the customer
```

The script validates its input: missing fields and unknown category values raise a clear error instead of silently producing a wrong score. It can also be used from Python:

```python
from predict import predict_churn

predict_churn(customer_dict)
# {'churn_probability': 0.751, 'threshold': 0.3, 'at_risk': True}
```

> Only load model files that you generated yourself or fully trust: `joblib` files can execute code when opened. Use the same scikit-learn version to load the model as the one used to create it.

## 9. Possible improvements

- Select the threshold on a validation set and from estimated business costs.
- Calibrate predicted probabilities and compare with gradient boosting.
- Explain individual predictions (for example with SHAP).
- Wrap the model in a small web interface (Streamlit or FastAPI).

## 10. Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter.

## Author

**AIJAMATINE Basma** — [GitHub](https://github.com/<AijamatineBasma>) · 
