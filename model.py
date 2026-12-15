import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("features_train.csv")
print(data.shape)
print(data.isnull().sum().sum(), "missing values")
data = data.fillna(data.median(numeric_only=True))      # median instead of ffill

x = data.drop("label", axis=1)
y = data["label"]
x = pd.get_dummies(x, drop_first=True)                  # fine if all columns are numbers

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, stratify=y, random_state=0)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

models = {
    "Logistic": LogisticRegression(max_iter=2000),
    "DecisionTree": DecisionTreeClassifier(random_state=0),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=0),
}

best_model, best_name, best_acc, best_pred = None, None, 0, None
analysis = []

for name, model in models.items():
    if name == "Logistic":
        model.fit(x_train_scaled, y_train)
        y_pred = model.predict(x_test_scaled)
    else:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

    acc = metrics.accuracy_score(y_test, y_pred)
    analysis.append({
        "model": name,
        "accuracy": round(acc * 100, 2),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
        "f1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
    })

    if acc > best_acc:
        best_model, best_name, best_acc, best_pred = model, name, acc, y_pred

print(pd.DataFrame(analysis))
print("Best:", best_name)
print(classification_report(y_test, best_pred, zero_division=0))

# one heatmap, for the best model only
heat = pd.crosstab(y_test, best_pred, rownames=["actual"], colnames=["predicted"])
plt.figure(figsize=(10, 8))
sns.heatmap(heat, annot=True, fmt="d", cmap="Greens")
plt.show()

# save for Flask
joblib.dump({"model": best_model, "scaler": scaler,
             "columns": list(x.columns), "uses_scaler": best_name == "Logistic"},
            "disease_model.joblib")