
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load competition data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sample = pd.read_csv("data/sample-solution.csv")

# Extract features from satellite image filenames
def extract_features(df, image_col):
    features = pd.DataFrame()
    names = df[image_col].astype(str)

    features["date_id"] = pd.to_numeric(
        names.str.extract(r"^(\d+)_")[0], errors="coerce"
    )
    features["row"] = pd.to_numeric(
        names.str.extract(r"_r(\d+)_")[0], errors="coerce"
    )
    features["column"] = pd.to_numeric(
        names.str.extract(r"_c(\d+)\.png$")[0], errors="coerce"
    )

    return features.fillna(0)

X = extract_features(train, "image")
X_test = extract_features(test, "Image")

y = train["rain_amount"].fillna(0)

# Train model
model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=15,
    l2_regularization=1.0,
    random_state=42
)

model.fit(X, np.log1p(y))

# Generate predictions
predictions = np.expm1(model.predict(X_test))
predictions = np.maximum(predictions, 0)

# Create submission
submission = sample.copy()
submission["Rain_amount"] = predictions

submission.to_csv("submission.csv", index=False)

print("Submission created successfully!")
print(submission.head())
print("Total predictions:", len(submission))
