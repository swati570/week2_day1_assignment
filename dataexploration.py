import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#load and inspect data(using sns library to load titanic data)
df = sns.load_dataset("titanic")

#showing first 10 rows
print("\n--- First 10 rows ---")
print(df.head(10))

print("\n--- shape of DataFrame---")
print(df.shape)

print("\n--- Data Types---")
print(df.dtypes)

print("\n --- Column Names----")
print(df.columns.tolist())

print("\n--- summary statistics---")
print(df.describe())

print("\n--- Missing Values per Column---")
print(df.isnull().sum())

#lets fill missing numeric values with mean
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)

print("\n---Missing values after fill--")
print(df.isnull().sum())


#now we will filter and sort
filtered_df = df[df['age'] > 30]
print("\n--- Passengers Age > 30 ---")
print(filtered_df.head())

# Sort: by fare in descending order
sorted_df = df.sort_values(by='fare', ascending=False)
print("\n--- Sorted by Fare Descending ---")
print(sorted_df.head())

#now we will group by and aggregate

group_avg_fare = df.groupby("class")["fare"].mean()
print("\n--- Average Fare by Class ---")
print(group_avg_fare)

#vizualizing
plt.figure(figsize=(6,4))
plt.hist(df["age"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram of Age")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Bar chart of average fare by class
plt.figure(figsize=(6,4))
group_avg_fare.plot(kind="bar", color="coral", edgecolor="black")
plt.title("Average Fare by Class")
plt.xlabel("Class")
plt.ylabel("Average Fare")
plt.show()

# EXTRA CHALLENGE: SAVE CLEANED DATA
# -------------------------
df.to_csv("processed_data.csv", index=False)
print("\nCleaned dataset saved as processed_data.csv")