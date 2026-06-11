import shutil
import os

def register_model():
    os.makedirs("models/registry",exist_ok=True)
    shutil.copy("models/model.joblib", "models/registry/model_v1.joblib")
