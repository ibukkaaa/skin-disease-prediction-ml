"""
Skin Disease Prediction Using Machine Learning Algorithms

Part A: Dataset loading & preprocessing
Part B: Regression algorithms (predicting Severity_Score)
Part C: Classification algorithms (predicting Disease_Class)
Part D: Comparison and analysis
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

# =================================================================
# PART A: DATASET CREATION AND PREPROCESSING
# =================================================================
print("="*70)
print("PART A: DATASET LOADING & PREPROCESSING")
print("="*70)

df = pd.read_csv("skin_disease_dataset.csv")
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 records:\n{df.head()}")

print(f"\nMissing values BEFORE handling:\n{df.isna().sum()[df.isna().sum() > 0]}")

# --- Handle missing values: impute numeric columns with median ---
numeric_cols_with_na = ["Age", "Duration_Days", "Pain_Level", "Sun_Exposure_Hours"]
imputer = SimpleImputer(strategy="median")
df[numeric_cols_with_na] = imputer.fit_transform(df[numeric_cols_with_na])
print(f"\nMissing values AFTER handling:\n{df.isna().sum().sum()} total missing values remain")

# --- Encode categorical target (Disease_Class) into numeric labels ---
label_encoder = LabelEncoder()
df["Disease_Class_Encoded"] = label_encoder.fit_transform(df["Disease_Class"])
class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
print(f"\nDisease_Class encoding map: {class_mapping}")
# (All other categorical-style inputs -- Gender, Itching, Redness, etc. --
#  were already numerically encoded 0/1 during dataset creation.)

# --- Separate input features (X) and target variables (y) ---
feature_cols = ["Age", "Gender", "Itching", "Redness", "Swelling", "Dryness",
                 "Rash", "Scaling", "Duration_Days", "Pain_Level",
                 "Sun_Exposure_Hours", "Family_History"]

X = df[feature_cols]
y_reg = df["Severity_Score"]                 # regression target
y_clf = df["Disease_Class_Encoded"]           # classification target

print(f"\nInput features (X): {feature_cols}  -> {len(feature_cols)} features")
print(f"Regression target: Severity_Score")
print(f"Classification target: Disease_Class (encoded)")

# --- Train/test split (80/20) — separate splits for reg & clf tasks ---
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

print(f"\nRegression split   -> train: {X_train_r.shape}, test: {X_test_r.shape}")
print(f"Classification split -> train: {X_train_c.shape}, test: {X_test_c.shape}")

# --- Feature scaling (needed for SVR/SVM/KNN/Logistic Regression) ---
scaler_r = StandardScaler().fit(X_train_r)
X_train_r_scaled = scaler_r.transform(X_train_r)
X_test_r_scaled = scaler_r.transform(X_test_r)

scaler_c = StandardScaler().fit(X_train_c)
X_train_c_scaled = scaler_c.transform(X_train_c)
X_test_c_scaled = scaler_c.transform(X_test_c)

print("\nFeature scaling applied via StandardScaler (mean=0, std=1).")

# =================================================================
# PART B: REGRESSION ALGORITHMS  (target = Severity_Score)
# =================================================================
print("\n" + "="*70)
print("PART B: REGRESSION ALGORITHMS")
print("="*70)

def eval_regressor(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "MAE": round(mae, 3), "MSE": round(mse, 3),
            "RMSE": round(rmse, 3), "R2_Score": round(r2, 3)}

reg_results = []

# 1. Linear Regression (single/overall)
lr = LinearRegression().fit(X_train_r_scaled, y_train_r)
reg_results.append(eval_regressor("Linear Regression", y_test_r, lr.predict(X_test_r_scaled)))

# 2. Multiple Linear Regression (same model, all features -> multiple regression)
mlr = LinearRegression().fit(X_train_r, y_train_r)  # unscaled, shows raw coefficients
reg_results.append(eval_regressor("Multiple Linear Regression", y_test_r, mlr.predict(X_test_r)))

# 3. Decision Tree Regression
dtr = DecisionTreeRegressor(max_depth=4, random_state=42).fit(X_train_r, y_train_r)
reg_results.append(eval_regressor("Decision Tree Regression", y_test_r, dtr.predict(X_test_r)))

# 4. Random Forest Regression
rfr = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42).fit(X_train_r, y_train_r)
reg_results.append(eval_regressor("Random Forest Regression", y_test_r, rfr.predict(X_test_r)))

# 5. Support Vector Regression
svr = SVR(kernel="rbf", C=10, epsilon=0.3).fit(X_train_r_scaled, y_train_r)
reg_results.append(eval_regressor("Support Vector Regression (SVR)", y_test_r, svr.predict(X_test_r_scaled)))

# 6. K-Nearest Neighbors Regression
knnr = KNeighborsRegressor(n_neighbors=5).fit(X_train_r_scaled, y_train_r)
reg_results.append(eval_regressor("K-Nearest Neighbors Regression", y_test_r, knnr.predict(X_test_r_scaled)))

reg_df = pd.DataFrame(reg_results).sort_values("R2_Score", ascending=False).reset_index(drop=True)
print(f"\nRegression Results (sorted by R2 Score):\n{reg_df.to_string(index=False)}")

# =================================================================
# PART C: CLASSIFICATION ALGORITHMS  (target = Disease_Class)
# =================================================================
print("\n" + "="*70)
print("PART C: CLASSIFICATION ALGORITHMS")
print("="*70)

def eval_classifier(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return {"Model": name, "Accuracy": round(acc, 3), "Precision": round(prec, 3),
            "Recall": round(rec, 3), "F1_Score": round(f1, 3)}

clf_results = []
confusion_matrices = {}

# 1. Logistic Regression
logreg = LogisticRegression(max_iter=1000).fit(X_train_c_scaled, y_train_c)
pred = logreg.predict(X_test_c_scaled)
clf_results.append(eval_classifier("Logistic Regression", y_test_c, pred))
confusion_matrices["Logistic Regression"] = confusion_matrix(y_test_c, pred)

# 2. K-Nearest Neighbors Classifier
knnc = KNeighborsClassifier(n_neighbors=5).fit(X_train_c_scaled, y_train_c)
pred = knnc.predict(X_test_c_scaled)
clf_results.append(eval_classifier("K-Nearest Neighbors", y_test_c, pred))
confusion_matrices["K-Nearest Neighbors"] = confusion_matrix(y_test_c, pred)

# 3. Decision Tree Classifier
dtc = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train_c, y_train_c)
pred = dtc.predict(X_test_c)
clf_results.append(eval_classifier("Decision Tree Classifier", y_test_c, pred))
confusion_matrices["Decision Tree Classifier"] = confusion_matrix(y_test_c, pred)

# 4. Random Forest Classifier
rfc = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42).fit(X_train_c, y_train_c)
pred = rfc.predict(X_test_c)
clf_results.append(eval_classifier("Random Forest Classifier", y_test_c, pred))
confusion_matrices["Random Forest Classifier"] = confusion_matrix(y_test_c, pred)

# 5. Support Vector Machine
svc = SVC(kernel="rbf", C=10, probability=True, random_state=42).fit(X_train_c_scaled, y_train_c)
pred = svc.predict(X_test_c_scaled)
clf_results.append(eval_classifier("Support Vector Machine (SVM)", y_test_c, pred))
confusion_matrices["Support Vector Machine (SVM)"] = confusion_matrix(y_test_c, pred)

# 6. Naive Bayes
nb = GaussianNB().fit(X_train_c, y_train_c)
pred = nb.predict(X_test_c)
clf_results.append(eval_classifier("Naive Bayes", y_test_c, pred))
confusion_matrices["Naive Bayes"] = confusion_matrix(y_test_c, pred)

clf_df = pd.DataFrame(clf_results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
print(f"\nClassification Results (sorted by Accuracy):\n{clf_df.to_string(index=False)}")

print(f"\nClass label mapping used in confusion matrices: {class_mapping}")
for name, cm in confusion_matrices.items():
    print(f"\nConfusion Matrix - {name}:\n{cm}")

# =================================================================
# PART D: COMPARISON AND ANALYSIS
# =================================================================
print("\n" + "="*70)
print("PART D: COMPARISON AND ANALYSIS")
print("="*70)

print(f"\nBest Regression Model: {reg_df.iloc[0]['Model']} (R2 = {reg_df.iloc[0]['R2_Score']})")
print(f"Best Classification Model: {clf_df.iloc[0]['Model']} (Accuracy = {clf_df.iloc[0]['Accuracy']})")

# --- Save comparison tables to CSV ---
reg_df.to_csv("regression_comparison.csv", index=False)
clf_df.to_csv("classification_comparison.csv", index=False)

# --- Plot 1: Regression R2 comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
colors_r = plt.cm.viridis(np.linspace(0.15, 0.85, len(reg_df)))
ax.barh(reg_df["Model"], reg_df["R2_Score"], color=colors_r)
ax.set_xlabel("R² Score")
ax.set_title("Regression Algorithms Comparison (R² Score)")
ax.invert_yaxis()
for i, v in enumerate(reg_df["R2_Score"]):
    ax.text(v, i, f" {v}", va="center")
plt.tight_layout()
plt.savefig("regression_comparison.png", dpi=150)
plt.close()

# --- Plot 2: Regression RMSE comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(reg_df["Model"], reg_df["RMSE"], color=colors_r)
ax.set_xlabel("RMSE (lower is better)")
ax.set_title("Regression Algorithms Comparison (RMSE)")
ax.invert_yaxis()
for i, v in enumerate(reg_df["RMSE"]):
    ax.text(v, i, f" {v}", va="center")
plt.tight_layout()
plt.savefig("regression_rmse_comparison.png", dpi=150)
plt.close()

# --- Plot 3: Classification metrics comparison (grouped bar) ---
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
x = np.arange(len(clf_df))
width = 0.2
for i, m in enumerate(metrics):
    ax.bar(x + i*width, clf_df[m], width, label=m)
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(clf_df["Model"], rotation=25, ha="right")
ax.set_ylabel("Score")
ax.set_title("Classification Algorithms Comparison")
ax.legend()
plt.tight_layout()
plt.savefig("classification_comparison.png", dpi=150)
plt.close()

# --- Plot 4: Best model's confusion matrix heatmap ---
best_clf_name = clf_df.iloc[0]["Model"]
best_cm = confusion_matrices[best_clf_name]
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(best_cm, cmap="Blues")
ax.set_xticks(range(len(class_mapping)))
ax.set_yticks(range(len(class_mapping)))
ax.set_xticklabels(label_encoder.classes_, rotation=30, ha="right")
ax.set_yticklabels(label_encoder.classes_)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix - {best_clf_name}")
for i in range(best_cm.shape[0]):
    for j in range(best_cm.shape[1]):
        ax.text(j, i, best_cm[i, j], ha="center", va="center",
                 color="white" if best_cm[i, j] > best_cm.max()/2 else "black")
plt.colorbar(im)
plt.tight_layout()
plt.savefig("best_classifier_confusion_matrix.png", dpi=150)
plt.close()

print("\nSaved: regression_comparison.csv, classification_comparison.csv")
print("Saved: regression_comparison.png, regression_rmse_comparison.png,")
print("       classification_comparison.png, best_classifier_confusion_matrix.png")
print("\nDone.")
