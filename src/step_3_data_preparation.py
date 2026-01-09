import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
# Load MGWO-reduced dataset
df = pd.read_csv("../data/raw/KD_MGWO_reduced_matrix.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
X = df.drop(columns=["Long-Term Effects"])
y = df["Long-Term Effects"]

print("\nTarget classes before encoding:")
print(y.value_counts())
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nEncoded target classes:")
print(dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)
