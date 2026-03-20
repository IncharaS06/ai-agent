import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.utils import resample

# =========================
# 🔹 1. LOAD DATA
# =========================
df = pd.read_csv("Final_Augmented_dataset_Diseases_and_Symptoms.csv")

# =========================
# 🔹 2. CLEAN COLUMNS
# =========================
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace(",", "")
df.columns = df.columns.str.replace(".", "")

# Rename target column
df = df.rename(columns={"diseases": "prognosis"})

# =========================
# 🔹 3. CLEAN DATA
# =========================
df = df.dropna(subset=["prognosis"])
df = df[df["prognosis"].astype(str).str.strip() != ""]

# =========================
# 🔥 4. REDUCE CLASSES (TOP 30)
# =========================
top_diseases = df["prognosis"].value_counts().head(30).index
df = df[df["prognosis"].isin(top_diseases)]

print("✅ Using diseases:", len(top_diseases))

# =========================
# 🔥 5. BALANCE DATASET
# =========================
df_balanced = pd.DataFrame()

for disease in df["prognosis"].unique():
    temp = df[df["prognosis"] == disease]
    temp = resample(temp, replace=True, n_samples=200, random_state=42)
    df_balanced = pd.concat([df_balanced, temp])

df = df_balanced

print("✅ Balanced dataset size:", df.shape)

# =========================
# 🔹 6. SPLIT FEATURES
# =========================
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# =========================
# 🔥 7. REMOVE WEAK FEATURES
# =========================
low_variance_cols = X.columns[X.sum() < 5]
X = X.drop(columns=low_variance_cols)

print("✅ Features after cleaning:", X.shape[1])

# =========================
# 🔥 8. FEATURE SELECTION
# =========================
selector = SelectKBest(chi2, k=150)
X_new = selector.fit_transform(X, y.factorize()[0])

selected_features = X.columns[selector.get_support()]

print("✅ Selected features:", len(selected_features))

# =========================
# 🔹 9. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X_new, y, test_size=0.2, stratify=y, random_state=42
)

# =========================
# 🔥 10. LABEL ENCODING (CRITICAL)
# =========================
le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

print("✅ Classes:", len(le.classes_))

# =========================
# 🔥 11. MODEL (STRONG XGBOOST)
# =========================
model = XGBClassifier(
    n_estimators=700,
    max_depth=10,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    reg_lambda=1,
    eval_metric='mlogloss',
    random_state=42
)

# =========================
# 🔹 12. TRAIN
# =========================
model.fit(X_train, y_train)

# =========================
# 🔹 13. EVALUATE
# =========================
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print(f"🔥 Train Accuracy: {train_acc:.4f}")
print(f"🔥 Test Accuracy: {test_acc:.4f}")

# =========================
# 🔹 14. SAVE FILES
# =========================
joblib.dump(model, "health_model.pkl")
joblib.dump(list(selected_features), "feature_names.pkl")
joblib.dump(le, "label_encoder.pkl")

print("✅ MODEL SAVED SUCCESSFULLY!")