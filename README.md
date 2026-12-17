# Fraud Detection Model (XGBoost)

A fraud model for a fictional bank, built for a group case in the Wake Forest MSBA program (Deacon Financial Services). The data is fictional. We submitted it as a group assignment, and I built the XGBoost model, the tuning, the review cutoff, and the August test in this notebook.

## The question

The bank gives a $200 new-money bonus. Some applicants are fraud, and a manual review costs $48. Which applications should be sent to review so the bank loses the least money to review costs and bonuses paid to fraud?

## What I did

- Trained and tuned on July applications, then tested once on August. August stayed untouched until the end.
- Used 10-fold cross validation on July with early stopping to tune the trees (depth, leaf size, row and column sampling, class weight, learning rate).
- Picked the review cutoff (0.21) using out-of-fold July predictions, because in-sample scores from trees are too confident.
- Compared against the team's logistic regression and the bank's current fraud score.
- Used a paired bootstrap on August to check that the lead over logistic regression was not noise.

## Results (August test set)

| Model | AUC |
|---|---|
| XGBoost | 0.873 |
| Logistic regression | 0.857 |
| Bank's current score | 0.626 |

- The engineered features mattered. XGBoost on raw bank columns only scored 0.772 AUC on August. With all features it scored 0.873.
- The AUC gap over logistic regression was 0.016 (95% bootstrap interval 0.013 to 0.020), so the lead is small but consistent.
- Trees are harder to explain than a logistic model. The notebook uses feature importance, SHAP values, and partial dependence plots to get some of that back.

## What is not here

The data is not included, so the notebook will not run as is. It expects `fraud_model_data.csv` and the logistic regression outputs from the earlier step of the case. The saved outputs in the notebook show the results.

Tools: Python, XGBoost, scikit-learn, pandas.
