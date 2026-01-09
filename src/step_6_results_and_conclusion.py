import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
df = pd.read_csv("../data/raw/KD_MGWO_reduced_matrix.csv")

X = df.drop(columns=["Long-Term Effects"])
y = df["Long-Term Effects"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        multi_class="multinomial",
        solver="lbfgs"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "SVM": SVC(
        kernel="rbf",
        probability=True
    )
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (Macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (Macro)": recall_score(y_test, y_pred, average="macro"),
        "F1 Score (Macro)": f1_score(y_test, y_pred, average="macro")
    })
results_df = pd.DataFrame(results)
print("\nMODEL COMPARISON RESULTS")
print(results_df)
best_model = results_df.sort_values(by="F1 Score (Macro)", ascending=False).iloc[0]

print("\nBEST MODEL SELECTED")
print(best_model)
