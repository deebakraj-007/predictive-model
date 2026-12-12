# Predictive Modeling Using Machine Learning

Predict whether a tumor is **malignant or benign** from 30 cell measurements
(Breast Cancer Wisconsin dataset, built into scikit-learn).

## Task requirements covered
| Requirement | Where |
|---|---|
| Apply algorithms (Linear/Logistic Regression, Decision Tree, Random Forest) | Section 3 of the script |
| Train and test models for accuracy | Train/test split (80/20) + 5-fold cross-validation |
| Visualize performance (confusion matrix, ROC curves) | `outputs/confusion_matrices.png`, `outputs/roc_curves.png` |

## Run
```
pip install -r requirements.txt
python predictive_modeling.py
```

## Results (test set, 114 samples)
| Model | Accuracy | CV Accuracy |
|---|---|---|
| Logistic Regression | 98.2% | 98.1% |
| Random Forest | 95.6% | 95.8% |
| Decision Tree | 93.9% | 92.1% |

Logistic Regression performed best; the data is close to linearly separable once scaled.
Linear Regression predicts continuous values, so its classification counterpart
(Logistic Regression) is used here.

## Outputs (`outputs/`)
- `confusion_matrices.png`, `roc_curves.png`, `model_comparison.png`, `feature_importance.png`
- `model_comparison.csv`

## Conclusion
All three models classify tumors with 94-98% accuracy. Recall on the malignant class
matters most in practice, since a missed malignant case is the costliest error.
