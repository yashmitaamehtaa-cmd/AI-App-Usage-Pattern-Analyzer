import shutil
import random
import pandas as pd

# Reproducible synthetic data
random.seed(42)

CSV_PATH = "dataset/app_usage.csv"
BACKUP_PATH = "dataset/app_usage.backup.csv"
TARGET_USERS = 100

ai_tools = ["ChatGPT", "Gemini", "Copilot", "Claude", "Perplexity"]
purposes = [
    "Education",
    "Coding",
    "Research",
    "Content Creation",
    "Problem Solving",
]
occupations = [
    "Student",
    "Developer",
    "Researcher",
    "Content Creator",
    "Other",
]

first_names = [
    "Aarav", "Aanya", "Ishaan", "Meera", "Rohan",
    "Anaya", "Kabir", "Diya", "Arjun", "Sana",
    "Vivaan", "Myra", "Aditya", "Kiara", "Reyansh",
]
last_names = [
    "Sharma", "Verma", "Mehta", "Kapoor", "Singh",
    "Gupta", "Malhotra", "Joshi", "Khan", "Patel",
]

# Backup before modifying
shutil.copy2(CSV_PATH, BACKUP_PATH)

# Load existing dataset
df = pd.read_csv(CSV_PATH, dtype={"Name": str, "Email": str})

# Ensure Name/Email columns exist
for col in ("Name", "Email"):
    if col not in df.columns:
        df[col] = ""

# Fill only missing Name/Email on existing users
for i in range(len(df)):
    if pd.isna(df.loc[i, "Name"]) or str(df.loc[i, "Name"]).strip() == "":
        df.loc[i, "Name"] = f"{random.choice(first_names)} {random.choice(last_names)}"
    if pd.isna(df.loc[i, "Email"]) or str(df.loc[i, "Email"]).strip() == "":
        df.loc[i, "Email"] = f"user{i + 1}@example.com"

# Generate only enough users to reach TARGET_USERS
needed = max(0, TARGET_USERS - len(df))
new_users = []

for i in range(len(df), len(df) + needed):
    new_users.append({
        "user_id": f"U{i + 1:03d}",
        "Name": f"{random.choice(first_names)} {random.choice(last_names)}",
        "Email": f"user{i + 1}@example.com",
        "social_media": round(random.uniform(0, 4), 1),
        "entertainment": round(random.uniform(0, 4), 1),
        "communication": round(random.uniform(0, 3), 1),
        "gaming": round(random.uniform(0, 4), 1),
        "productivity": round(random.uniform(0, 5), 1),
        "social_media_frequency": random.randint(1, 20),
        "entertainment_frequency": random.randint(1, 15),
        "communication_frequency": random.randint(1, 25),
        "gaming_frequency": random.randint(1, 12),
        "productivity_frequency": random.randint(1, 20),
        "occupation": random.choice(occupations),
        "chatgpt_hours": round(random.uniform(0, 3), 1),
        "gemini_hours": round(random.uniform(0, 3), 1),
        "copilot_hours": round(random.uniform(0, 3), 1),
        "claude_hours": round(random.uniform(0, 3), 1),
        "perplexity_hours": round(random.uniform(0, 3), 1),
        "primary_ai_tool": random.choice(ai_tools),
        "ai_usage_purpose": random.choice(purposes),
        "weekly_usage_days": random.randint(1, 7),
        "subscription_type": random.choice(["Free", "Paid"]),
        "satisfaction_score": random.randint(1, 5),
        "productivity_score": random.randint(1, 10),
    })

if new_users:
    df = pd.concat([df, pd.DataFrame(new_users)], ignore_index=True)

# Fill AI metadata ONLY where missing (preserves existing rows)
ai_defaults = {
    "occupation": lambda: random.choice(occupations),
    "primary_ai_tool": lambda: random.choice(ai_tools),
    "ai_usage_purpose": lambda: random.choice(purposes),
    "weekly_usage_days": lambda: random.randint(1, 7),
    "subscription_type": lambda: random.choice(["Free", "Paid"]),
    "satisfaction_score": lambda: random.randint(1, 5),
    "productivity_score": lambda: random.randint(1, 10),
}
for tool in ["chatgpt", "gemini", "copilot", "claude", "perplexity"]:
    ai_defaults[f"{tool}_hours"] = lambda: round(random.uniform(0, 3), 1)

for col, gen in ai_defaults.items():
    if col not in df.columns:
        df[col] = pd.NA
    mask = df[col].isna()
    if mask.any():
        df.loc[mask, col] = [gen() for _ in range(int(mask.sum()))]

df.to_csv(CSV_PATH, index=False)

print(f"Backup saved to {BACKUP_PATH}")
print("Total Users:", len(df))
print("Dataset Shape:", df.shape)
print("\nAI Tools Usage Summary:")
print(df[[
    "chatgpt_hours",
    "gemini_hours",
    "copilot_hours",
    "claude_hours",
    "perplexity_hours",
]].mean())
print("\nMissing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
