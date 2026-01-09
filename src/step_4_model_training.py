import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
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
lr_model = LogisticRegression(
    max_iter=1000,
    multi_class="multinomial",
    solver="lbfgs"
)
lr_model.fit(X_train, y_train)
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)
svm_model = SVC(
    kernel="rbf",
    probability=True
)
svm_model.fit(X_train, y_train)
models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model,
    "SVM": svm_model
}

predictions = {}

for name, model in models.items():
    predictions[name] = model.predict(X_test)
    print(f"{name} trained successfully")
