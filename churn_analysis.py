from pathlib import Path
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telecom_churn_sample.csv"
OUT = ROOT / "outputs"
SQL_DIR = ROOT / "sql"
OUT.mkdir(exist_ok=True)

# 1. Load and inspect
df = pd.read_csv(DATA)
print("Shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# 2. Basic cleaning
df = df.drop_duplicates().copy()
df["churn"] = pd.to_numeric(df["churn"], errors="coerce")
df = df.dropna(subset=["churn"])
df["churn"] = df["churn"].astype(int)

# 3. Exploratory analysis
churn_rate = df["churn"].mean()
print(f"\nOverall churn rate: {churn_rate:.1%}")

contract_summary = (df.groupby("contract_type", as_index=False)
                    .agg(customers=("customer_id", "count"),
                         churn_rate=("churn", "mean"),
                         avg_monthly_charges=("monthly_charges", "mean")))
print("\nChurn by contract:\n", contract_summary)

plt.figure(figsize=(8, 5))
sns.barplot(data=contract_summary, x="contract_type", y="churn_rate")
plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn rate")
plt.xlabel("Contract type")
plt.tight_layout()
plt.savefig(OUT / "churn_by_contract.png", dpi=150)
plt.close()

# 4. SQL aggregation using SQLite
db_path = OUT / "telecom_churn.db"
with sqlite3.connect(db_path) as conn:
    df.to_sql("customers", conn, if_exists="replace", index=False)
    sql = """
    SELECT contract_type,
           COUNT(*) AS customer_count,
           ROUND(AVG(churn) * 100, 2) AS churn_percent,
           ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges
    FROM customers
    GROUP BY contract_type
    ORDER BY churn_percent DESC;
    """
    sql_result = pd.read_sql_query(sql, conn)
    sql_result.to_csv(OUT / "sql_churn_by_contract.csv", index=False)
    print("\nSQL result:\n", sql_result)

# 5. Prepare features and train/test split
target = "churn"
drop_cols = ["customer_id", target]
X = df.drop(columns=drop_cols)
y = df[target]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)

# 6. Evaluate
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
metrics = {
    "Accuracy": accuracy_score(y_test, pred),
    "Precision": precision_score(y_test, pred, zero_division=0),
    "Recall": recall_score(y_test, pred, zero_division=0),
    "F1 score": f1_score(y_test, pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, proba)
}
with open(OUT / "model_metrics.txt", "w", encoding="utf-8") as f:
    for name, value in metrics.items():
        f.write(f"{name}: {value:.4f}\n")
    f.write("\nClassification report:\n")
    f.write(classification_report(y_test, pred, zero_division=0))
print("\nMetrics:", metrics)

# 7. Explain model with permutation importance (model-agnostic)
perm = permutation_importance(
    model, X_test, y_test, n_repeats=8, random_state=42,
    scoring="roc_auc"
)
importance = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std
}).sort_values("importance_mean", ascending=False)
importance.to_csv(OUT / "feature_importance.csv", index=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=importance, x="importance_mean", y="feature")
plt.title("Permutation Feature Importance")
plt.xlabel("Mean decrease in ROC-AUC when shuffled")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=150)
plt.close()

# 8. Score all customers and create segments
all_prob = model.predict_proba(X)[:, 1]
scored = df[["customer_id", "tenure_months", "monthly_charges"]].copy()
scored["churn_probability"] = all_prob
scored["predicted_churn"] = (all_prob >= 0.5).astype(int)
scored.to_csv(OUT / "churn_predictions.csv", index=False)

# Illustrative business segments based on probability and customer activity.
def segment(row):
    if row["churn_probability"] >= 0.60:
        return "At Risk"
    if row["tenure_months"] <= 6 and row["churn_probability"] < 0.60:
        return "Dormant / New"
    return "Loyal / Stable"

scored["customer_segment"] = scored.apply(segment, axis=1)
scored.to_csv(OUT / "customer_segments.csv", index=False)

print("\nProject complete. Check the outputs folder.")
