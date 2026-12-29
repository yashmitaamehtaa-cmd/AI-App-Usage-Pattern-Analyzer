
# AI APP USAGE PATTERN ANALYZER
# DATA CLEANING AND ANALYSIS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("AI App Usage Pattern Analyzer")
print("Libraries Imported Successfully!")

# 1. Loading Dataset

df = pd.read_csv("dataset/app_usage.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

# 2. Checking Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

# 3. Checking Required Columns

app_columns = [
    "social_media",
    "entertainment",
    "communication",
    "gaming",
    "productivity"
]

frequency_columns = [
    "social_media_frequency",
    "entertainment_frequency",
    "communication_frequency",
    "gaming_frequency",
    "productivity_frequency"
]

required_columns = [
    "user_id", "Name", "Email"
] + app_columns + frequency_columns

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# 4. Handling Missing Values

# Keep Name and Email columns
df["Name"] = df["Name"].astype("string").fillna("Not provided")
df["Email"] = df["Email"].astype("string").fillna("Not provided")
# Convert numerical columns into numeric format
numeric_columns = app_columns + frequency_columns

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing numerical values with column median
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# 5. Checking Duplicate Records

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

# 6. Checking Unique Values

print("\nUnique Values:")

for col in df.columns:
    print(col, ":", df[col].nunique())

# 7. Saving Cleaned Dataset

output_file = "AI_App_Usage_Cleaned.xlsx"

df.to_excel(output_file, index=False)

print("\nCleaned Dataset Saved Successfully!")
print("File Name:", output_file)

# 8. Loading Cleaned Dataset

cleaned_df = pd.read_excel(output_file)

print("\nCleaned Dataset Loaded Successfully!")
print(cleaned_df.head())

print("\nCleaned Dataset Shape:")
print(cleaned_df.shape)

# 9. Basic Dataset Summary

print("\n===== BASIC DATASET SUMMARY =====")

print("\nTotal Participants:")
print(len(cleaned_df))

print("\nColumn Names:")
print(cleaned_df.columns.tolist())

print("\nData Types:")
print(cleaned_df.dtypes)

print("\nStatistical Summary:")
print(cleaned_df.describe(include="all"))

# 10. Most Used AI Application Categories

print("\n===== MOST USED AI APPLICATION =====")

app_usage = cleaned_df[app_columns].sum().sort_values(
    ascending=False
)

print("\nTotal Usage by Category:")
print(app_usage)

print("\nMost Used AI Application Category:")
print(app_usage.idxmax())

print("\nTotal Usage:")
print(app_usage.sum())

# 11. AI Application Usage Frequency Analysis

print("\n===== AI APP USAGE FREQUENCY =====")

for column in frequency_columns:
    print(f"\n{column}:")
    print(cleaned_df[column].value_counts().sort_index())

# Average frequency for each category
average_frequency = cleaned_df[frequency_columns].mean()

print("\nAverage Usage Frequency:")
print(average_frequency)

print("\nHighest Average Usage Frequency:")
print(average_frequency.idxmax())

print("\nTotal Responses:")
print(cleaned_df.shape[0])

# 12. Data Visualization - Most Used AI Apps

plt.figure(figsize=(10, 6))

app_usage.plot(kind="bar")

plt.title("Most Used AI Application Categories")
plt.xlabel("AI Application Categories")
plt.ylabel("Total Usage")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Most_Used_AI_Apps.png")
plt.show()

# 13. Data Visualization - Usage Frequency

plt.figure(figsize=(10, 6))

average_frequency.plot(kind="bar")

plt.title("Average AI Application Usage Frequency")
plt.xlabel("AI Application Categories")
plt.ylabel("Average Frequency")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("AI_Usage_Frequency.png")
plt.show()

# 14. Important Data Insights

print("\n===== IMPORTANT DATA INSIGHTS =====")

print("\n1. Total Survey Participants:")
print(len(cleaned_df))

print("\n2. Most Used AI Application:")
print(app_usage.idxmax())

print("\n3. Highest Average Usage Frequency:")
print(average_frequency.idxmax())

# 15. Creating Final Data Analysis Report

with open("Data_Analysis_Report.txt", "w") as file:

    file.write("AI APP USAGE PATTERN ANALYZER\n")
    file.write("FINAL DATA ANALYSIS REPORT\n")
    file.write("--------------------------------\n\n")

    file.write(f"Total Participants: {len(cleaned_df)}\n")

    file.write("\nMost Used AI Application Categories:\n")
    file.write(app_usage.to_string())

    file.write("\n\nAverage Usage Frequency:\n")
    file.write(average_frequency.to_string())

    file.write(
        f"\n\nMost Used Category: {app_usage.idxmax()}\n"
    )

    file.write(
        f"\nHighest Average Frequency: {average_frequency.idxmax()}\n"
    )

print("\nFinal Data Analysis Report Created Successfully!")

# 16. Final Project Verification

print("\n===== FINAL PROJECT VERIFICATION =====")

final_df = pd.read_excel(output_file)

print("\nFinal Dataset Shape:")
print(final_df.shape)

print("\nMissing Values:")
print(final_df.isnull().sum().sum())

print("\nDuplicate Rows:")
print(final_df.duplicated().sum())

print("\nName and Email Columns:")
print(final_df[["Name", "Email"]].head())

print("\nFinal Verification Completed!")

# 17. Creating Project Summary

with open("Data_Lead_Project_Summary.txt", "w") as file:

    file.write("AI APP USAGE PATTERN ANALYZER\n")
    file.write("DATA ANALYSIS PROJECT SUMMARY\n")
    file.write("================================\n\n")

    file.write("1. Dataset Loaded Successfully\n")
    file.write("2. Name and Email Columns Preserved\n")
    file.write("3. Missing Values Checked and Handled\n")
    file.write("4. Duplicate Records Checked\n")
    file.write("5. Data Types Checked\n")
    file.write("6. AI App Usage Analysis Completed\n")
    file.write("7. Usage Frequency Analysis Completed\n")
    file.write("8. Data Visualizations Created\n")
    file.write("9. Important Insights Extracted\n")
    file.write("10. Cleaned Dataset Saved Successfully\n")

print("\nProject Summary Created Successfully!")
print("\nAI APP USAGE PATTERN ANALYZER COMPLETED!")
