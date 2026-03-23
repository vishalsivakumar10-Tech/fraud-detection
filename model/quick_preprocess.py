import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("../dataset/heart_disease_uci.csv")

print("Original Shape:", data.shape)

# Replace '?' with NaN
data.replace("?", np.nan, inplace=True)

# Convert everything to numeric (force convert)
data = data.apply(lambda col: pd.to_numeric(col, errors="coerce"))

# Fill missing numeric values with median
data.fillna(data.median(numeric_only=True), inplace=True)

print("After Cleaning Shape:", data.shape)

# If target column name is different, rename last column
if "target" not in data.columns:
    data.rename(columns={data.columns[-1]: "target"}, inplace=True)

# Convert target to binary (0 = no disease, 1 = disease)
data["target"] = data["target"].apply(lambda x: 1 if x > 0 else 0)

# Train-test split
train_df, test_df = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)

# Save processed files
train_df.to_csv("../dataset/heart_train_processed.csv", index=False)
test_df.to_csv("../dataset/heart_test_processed.csv", index=False)

print("✅ Preprocessing completed successfully!")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)