import { FeatureScope, ImbalanceStrategy } from './types';

export function generateSklearnReferenceCode(
  strategy: ImbalanceStrategy,
  featureScope: FeatureScope
): string {
  const dropCols =
    featureScope === 'pre_call'
      ? `["y", "duration"]  # Exclude call duration to prevent post-hoc target leakage`
      : `["y"]`;

  const classWeightParam =
    strategy === 'balanced_weights' ? `"balanced"` : `None`;

  const resampleBlock =
    strategy === 'smote_oversampling'
      ? `from imblearn.over_sampling import SMOTE

# Apply SMOTE strictly on the training split (never on test data)
smote = SMOTE(random_state=42)
X_train_fit, y_train_fit = smote.fit_resample(X_train_proc, y_train)`
      : `# Fit directly on stratified training split with class_weight=${classWeightParam}
X_train_fit, y_train_fit = X_train_proc, y_train`;

  return `import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# 1. Load UCI Bank Marketing dataset (n=4,521 | 11.52% positive minority class)
df = pd.read_csv("bank.csv", sep=";")
y = (df["y"] == "yes").astype(int)
X = df.drop(columns=${dropCols})
X["was_previously_contacted"] = (X["pdays"] >= 0).astype(int)

# 2. Stratified 80/20 split preserves the 11.52% minority prevalence
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

${resampleBlock}

# 3. Train imbalance-aware classifiers
models = {
    "Weighted Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000, class_weight=${classWeightParam}, random_state=42
    ),
    "Balanced Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=7, min_samples_leaf=8,
        class_weight=${strategy === 'balanced_weights' ? '"balanced_subsample"' : 'None'}, random_state=42
    ),
    "Weighted Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.09,
        class_weight=${classWeightParam}, random_state=42
    ),
}

# 4. Evaluate with imbalance-appropriate metrics (Precision, Recall, F1, ROC-AUC, PR-AUC)
for name, clf in models.items():
    clf.fit(X_train_fit, y_train_fit)
    probs = clf.predict_proba(X_test_proc)[:, 1]
    preds = (probs >= 0.50).astype(int)
    print(f"\\n=== {name} ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f} | PR-AUC: {average_precision_score(y_test, probs):.4f}")
    print("Confusion Matrix:\\n", confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=3))
`;
}
