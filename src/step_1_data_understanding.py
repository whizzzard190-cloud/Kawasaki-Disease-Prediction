import pandas as pd
# Raw data
df_original = pd.read_csv("../data/raw/KAWASAKI_ORIGINAL.csv")
df_cleaned = pd.read_csv("../data/raw/KAWASAKI-CLEANED.csv")

# Preprocessed & engineered data
df_preprocessed = pd.read_csv("../data/raw/KD_preprocessed_feature_matrix.csv")
df_adasyn = pd.read_csv("../data/raw/KD_ADASYN_feature_matrix.csv")
df_mgwo = pd.read_csv("../data/raw/KD_MGWO_reduced_matrix.csv")
def dataset_summary(name, df):
    print(f"\n{'='*50}")
    print(f"{name} DATASET")
    print(f"{'='*50}")
    print("Shape:", df.shape)

    if "Long-Term Effects" in df.columns:
        print("Target distribution:")
        print(df["Long-Term Effects"].value_counts())
    else:
        print("Target column 'Long-Term Effects' not present in this dataset.")
dataset_summary("ORIGINAL", df_original)
dataset_summary("CLEANED", df_cleaned)
dataset_summary("PREPROCESSED", df_preprocessed)
dataset_summary("ADASYN", df_adasyn)
dataset_summary("MGWO REDUCED", df_mgwo)
