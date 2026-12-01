# Skin Disease Prediction using Machine Learning

Compares **12 machine learning algorithms** on a skin-disease symptom dataset for two tasks:

- **Regression:** predict a continuous **severity score** (0–10)
- **Classification:** predict the **disease class** (Acne, Contact Dermatitis, Eczema, Fungal Infection, Psoriasis)

## Dataset

`skin_disease_dataset.csv` has 100 synthetic patient records with 12 features: age, gender, itching, redness, swelling, dryness, rash, scaling, duration (days), pain level, sun exposure (hours) and family history. It uses an 80 / 20 train-test split.

## Results

### Regression: predicting severity score

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** | **0.849** | **1.047** | **0.766** |
| Support Vector Regression | 1.029 | 1.333 | 0.621 |
| Random Forest Regression | 1.340 | 1.503 | 0.518 |
| KNN Regression | 1.404 | 1.667 | 0.407 |
| Decision Tree Regression | 1.811 | 2.134 | 0.029 |

Linear Regression wins because the severity score is close to a linear combination of the symptom features. The tree-based models overfit the small dataset.

### Classification: predicting disease class

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.45** | **0.557** | **0.45** | **0.442** |
| K-Nearest Neighbors | 0.35 | 0.267 | 0.35 | 0.300 |
| Decision Tree | 0.35 | 0.433 | 0.35 | 0.340 |
| SVM | 0.30 | 0.266 | 0.30 | 0.265 |
| Random Forest | 0.25 | 0.157 | 0.25 | 0.193 |
| Naive Bayes | 0.25 | 0.175 | 0.25 | 0.200 |

Classifying 5 classes from 100 rows is hard: the classes overlap heavily on these symptoms, and there are only about 16 test rows per class. This shows why more data, or richer inputs like images, are needed. The image-based follow-up is **[skin-disease-cnn](https://github.com/ibukkaaa/skin-disease-cnn)**, which reaches 87% accuracy.

| Regression comparison | Classification comparison |
|---|---|
| ![Regression](results/regression_comparison.png) | ![Classification](results/classification_comparison.png) |

## Project structure

```
├── Skin_Disease_Prediction_ML_Project.ipynb  # full notebook: preprocessing → models → analysis
├── ml_pipeline.py                            # same pipeline as a script, saves the charts
├── skin_disease_dataset.csv
├── regression_comparison.csv / classification_comparison.csv
└── results/                                  # comparison charts + best-model confusion matrix
```

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib
python ml_pipeline.py
```

## Tech stack

Python · scikit-learn · Pandas · NumPy · Matplotlib

---
**Author:** [Aaqib Faiyad](https://www.linkedin.com/in/aaqib-faiyad-09853126a/)
