import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from xgboost import XGBClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# ===========================
# Step 1: Load Dataset
# ===========================

phishing_df = pd.read_csv("structured_data_phishing.csv")
legitimate_df = pd.read_csv("structured_data_legitimate.csv")

phishing_df["label"] = 1
legitimate_df["label"] = 0

data = pd.concat([phishing_df, legitimate_df], axis=0).reset_index(drop=True)

X = data.drop(["URL", "label"], axis=1)
y = data["label"]

# ===========================
# Step 2: Train-Test Split
# ===========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

# ===========================
# Step 3: Scaling
# ===========================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===========================
# 1️⃣ XGBoost
# ===========================

xgb_model = XGBClassifier(
    n_estimators=600,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_proba = xgb_model.predict_proba(X_test)[:,1]

# ===========================
# 2️⃣ Random Forest
# ===========================

rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_proba = rf_model.predict_proba(X_test)[:,1]

# ===========================
# 3️⃣ SVM
# ===========================

svm_model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    probability=True,
    random_state=42
)

svm_model.fit(X_train_scaled, y_train)
svm_proba = svm_model.predict_proba(X_test_scaled)[:,1]

# ===========================
# 4️⃣ Isolation Forest (Anomaly)
# ===========================

X_train_legit = X_train[y_train == 0]
X_train_legit_scaled = scaler.fit_transform(X_train_legit)

iso_model = IsolationForest(
    n_estimators=400,
    contamination=0.3,
    random_state=42,
    n_jobs=-1
)

iso_model.fit(X_train_legit_scaled)

iso_scores = iso_model.decision_function(X_test_scaled)
iso_pred = (iso_scores < np.percentile(iso_scores, 30)).astype(int)

# ===========================
# 5️⃣ Weighted Hybrid Fusion
# ===========================

final_score = (
    0.35 * xgb_proba +
    0.30 * rf_proba +
    0.25 * svm_proba +
    0.10 * iso_pred
)

final_pred = (final_score > 0.55).astype(int)

# ===========================
# Step 6: Evaluation
# ===========================

print("\n🔥 FINAL 4-MODEL HYBRID RESULTS 🔥\n")

print("Accuracy:", accuracy_score(y_test, final_pred))
print("ROC-AUC:", roc_auc_score(y_test, final_score))

print("\nClassification Report:\n")
print(classification_report(y_test, final_pred, digits=4))

cm = confusion_matrix(y_test, final_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - 4 Model Hybrid")
plt.show()

# ===========================
# Save Models
# ===========================

joblib.dump(xgb_model, "xgb_model.pkl")
joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(iso_model, "iso_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ All models saved successfully!") 