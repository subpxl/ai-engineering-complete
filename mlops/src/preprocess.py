import pandas as pd
import os

def preprocess(df):
    # Rename the actual label column to a clean name
    if "Churn?" in df.columns:
        df = df.rename(columns={"Churn?": "target"})

    # Drop columns that are identifiers and not useful for prediction
    df = df.drop(columns=["Phone"], errors="ignore")

    # Convert "True." / "False." strings in target to 1 / 0
    if df["target"].dtype == object:
        df["target"] = df["target"].map({"True.": 1, "False.": 0})

    df = df.dropna()

    # One-hot encode remaining categorical columns (State, Int'l Plan, VMail Plan)
    df = pd.get_dummies(df)

    # ✅ Save preprocessed data to data/processed/
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/processed.csv", index=False)

    return df

def split(df):
    from sklearn.model_selection import train_test_split
    X = df.drop("target", axis=1)
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=43)
