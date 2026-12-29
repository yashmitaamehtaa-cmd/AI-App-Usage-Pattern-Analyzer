import matplotlib
print("Matplotlib Backend:", matplotlib.get_backend())
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load dataset
data = pd.read_csv("dataset/app_usage.csv")

# 2. Select numerical features
X = data[
    [
        "social_media",
        "entertainment",
        "communication",
        "gaming",
        "productivity"
    ]
]

# 3. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Create K-Means model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# 5. Train the model
data["cluster"] = model.fit_predict(X_scaled)

# 6. Display user clusters
print("\nUSER CLUSTER RESULTS")
print(data[["user_id", "cluster"]])

# 7. Analyze cluster averages
print("\nCLUSTER AVERAGES")
print(data.groupby("cluster")[X.columns.tolist()].mean())

cluster_names = {
    0: "Social Media Dominant",
    1: "Productivity Focused",
    2: "Mixed Usage"
}

data["usage_pattern"] = data["cluster"].map(cluster_names)

print("\nFINAL AI PREDICTIONS")
print(data[["user_id", "usage_pattern"]])

import matplotlib.pyplot as plt

cluster_avg = data.groupby("cluster")[X.columns].mean()

plt.figure(figsize=(10, 6))

cluster_avg.plot(kind="bar")

plt.title("AI App Usage Pattern Analyzer")
plt.xlabel("User Cluster")
plt.ylabel("Average Usage (Hours)")

plt.xticks(rotation=0)
plt.tight_layout()

plt.show(block=True)

print("Graph displayed successfully!")

# FREQUENCY PREDICTION

import pandas as pd

data = pd.read_csv("dataset/app_usage.csv")

# Input features (usage hours)
X = data[[
    "social_media",
    "entertainment",
    "communication",
    "gaming",
    "productivity"
]]

# Target (daily social media opening frequency)
y = data["social_media_frequency"]

print("\nINPUT DATA:")
print(X.head())

print("\nTARGET DATA:")
print(y.head())
# FREQUENCY PREDICTION MODEL

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
frequency_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
frequency_model.fit(X_train, y_train)

# Predict frequency
y_pred = frequency_model.predict(X_test)

# Evaluate model
print("\nFREQUENCY PREDICTION RESULTS")
print("Actual Values:", list(y_test))
print("Predicted Values:", y_pred)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
# 1. Split Dataset

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 2. Create Prediction Model

frequency_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 3. Train Model

frequency_model.fit(X_train, y_train)

print("\nFrequency Prediction Model Trained Successfully!")

# 4. Make Predictions

y_pred = frequency_model.predict(X_test)

print("\nActual Frequency:")
print(y_test.values)

print("\nPredicted Frequency:")
print(y_pred)

# 5. Evaluate Model

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)
# NEW USER PREDICTION

print("\nNEW USER PREDICTION")

social = float(input("Enter social media usage hours: "))
entertainment = float(input("Enter entertainment usage hours: "))
communication = float(input("Enter communication usage hours: "))
gaming = float(input("Enter gaming usage hours: "))
productivity = float(input("Enter productivity usage hours: "))

new_user = [[
    social,
    entertainment,
    communication,
    gaming,
    productivity
]]

prediction = frequency_model.predict(new_user)

print("\nPredicted Daily Social Media Opening Frequency:", round(prediction[0], 2))
# SAVE PREDICTION RESULT

result = pd.DataFrame({
    "social_media": [social],
    "entertainment": [entertainment],
    "communication": [communication],
    "gaming": [gaming],
    "productivity": [productivity],
    "predicted_frequency": [round(prediction[0], 2)]
})

result.to_excel("User_Prediction_Result.xlsx", index=False)

print("\nPrediction saved successfully!")