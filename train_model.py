import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("odisha_cleaned.csv")

print("Dataset Loaded Successfully!\n")

# =========================================
# CHECK MISSING VALUES
# =========================================

print("Missing Values:\n")
print(df.isnull().sum())

# Remove missing values
df = df.dropna()

print("\nMissing values removed successfully!\n")

# =========================================
# REMOVE DUPLICATES
# =========================================

df = df.drop_duplicates()

print("Duplicate rows removed successfully!\n")

# =========================================
# REMOVE INVALID VALUES
# =========================================

df = df[
    (df['Rainfall'] > 0) &
    (df['Area'] > 0) &
    (df['Yield'] > 0)
]

print("Invalid values removed successfully!\n")

# =========================================
# REMOVE OUTLIERS
# =========================================

upper_limit = df['Yield'].quantile(0.99)

df = df[df['Yield'] < upper_limit]

print("Outliers removed successfully!\n")

# =========================================
# ENCODE CROP COLUMN
# =========================================

df = pd.get_dummies(df, columns=['Crop'])

print("Crop column encoded successfully!\n")

# =========================================
# INPUT FEATURES
# =========================================

X = df.drop(columns=['Yield', 'Production', 'Year'])

# =========================================
# TARGET VARIABLE
# =========================================

y = df['Yield']

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Dataset split successfully!\n")

# =========================================
# CREATE MODEL
# =========================================

model = LinearRegression()

# =========================================
# TRAIN MODEL
# =========================================

model.fit(X_train, y_train)

print("Model trained successfully!\n")

# =========================================
# PREDICTIONS
# =========================================

y_pred = model.predict(X_test)

# =========================================
# EVALUATION METRICS
# =========================================

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("=================================")
print("MODEL EVALUATION")
print("=================================")

print(f"MSE: {mse}")
print(f"MAE: {mae}")
print(f"R2 Score: {r2}")

# =========================================
# SAVE METRICS TO TXT FILE
# =========================================

with open("model_results.txt", "w") as file:

    file.write("CROP YIELD PREDICTION MODEL RESULTS\n")
    file.write("===================================\n\n")

    file.write(f"MSE: {mse}\n")
    file.write(f"MAE: {mae}\n")
    file.write(f"R2 Score: {r2}\n\n")

    file.write("MODEL COEFFICIENTS\n")
    file.write("==================\n")

    for feature, coef in zip(X.columns, model.coef_):
        file.write(f"{feature}: {coef}\n")

    file.write(f"\nIntercept: {model.intercept_}\n")

print("Metrics saved to model_results.txt\n")

# =========================================
# SAVE PREDICTIONS TO CSV
# =========================================

results_df = pd.DataFrame({
    'Actual Yield': y_test.values,
    'Predicted Yield': y_pred
})

results_df.to_csv("predictions.csv", index=False)

print("Predictions saved to predictions.csv\n")

# =========================================
# SAVE MODEL
# =========================================

pickle.dump(model, open("model.pkl", "wb"))

pickle.dump(X.columns, open("columns.pkl", "wb"))

print("Model saved successfully!\n")

# =========================================
# GRAPH 1
# ACTUAL VS PREDICTED
# =========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")

plt.title("Actual vs Predicted Yield")

plt.savefig("actual_vs_predicted.png")

plt.close()

print("Actual vs Predicted graph saved!\n")

# =========================================
# GRAPH 2
# RAINFALL VS YIELD
# =========================================

plt.figure(figsize=(8,6))

plt.scatter(df['Rainfall'], df['Yield'])

plt.xlabel("Rainfall")
plt.ylabel("Yield")

plt.title("Rainfall vs Yield")

plt.savefig("rainfall_vs_yield.png")

plt.close()

print("Rainfall vs Yield graph saved!\n")

# =========================================
# FINAL MESSAGE
# =========================================

print("=================================")
print("ALL FILES SAVED SUCCESSFULLY")
print("=================================")