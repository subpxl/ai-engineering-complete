from sklearn.linear_model import LogisticRegression
import joblib
import json

def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    joblib.dump(model, "models/model.joblib")
    # Save feature column names for consistent inference
    feature_cols = list(X_train.columns)
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    return model
