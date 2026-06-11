import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

df = pd.read_csv('data.csv')

X = df[['feature1', 'feature2']]
y = df['label']


# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
model_dir = './model/'
os.makedirs(model_dir, exist_ok=True)
joblib.dump(model, os.path.join(model_dir, 'model.joblib'))