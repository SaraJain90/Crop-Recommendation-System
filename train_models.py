"""
Crop Recommendation System - Model Training & Comparison
Trains multiple ML models on soil/climate data to recommend the best crop.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pickle
import json

df = pd.read_csv("Crop_recommendation.csv")
print("Dataset shape:", df.shape)
print("Crops:", df['label'].nunique(), "unique classes")
print(df.head())

FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET = 'label'

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
}

results = {}
trained_models = {}


for name, model in models.items():
    if name in ["KNN", "SVM"]:
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')

    results[name] = {"accuracy": acc, "f1_macro": f1}
    trained_models[name] = model

    print(f"\n{name}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  F1 (macro): {f1:.4f}")


results_df = pd.DataFrame(results).T.sort_values("accuracy", ascending=False)
print("\n=== Model Comparison ===")
print(results_df)

results_df.to_csv("model_comparison.csv")

rf = trained_models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n=== Feature Importance (Random Forest) ===")
print(importances)

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='seagreen')
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()

plt.figure(figsize=(8, 5))
results_df[['accuracy', 'f1_macro']].plot(kind='bar')
plt.title("Model Comparison: Accuracy vs F1-Score")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120)
plt.close()

best_model_name = results_df.index[0]
best_model = trained_models[best_model_name]

if best_model_name in ["KNN", "SVM"]:
    best_preds = best_model.predict(X_test_scaled)
else:
    best_preds = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()

with open("trained_models.pkl", "wb") as f:
    pickle.dump({
        "models": trained_models,
        "scaler": scaler,
        "features": FEATURES,
        "classes": sorted(y.unique().tolist()),
        "results": results
    }, f)

print("\nAll models trained and saved. Best model:", best_model_name)
