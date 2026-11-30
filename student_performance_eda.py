# Student Performance Analysis Using EDA
# Created by: Anil

# Importing Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Creating Dataset
data = {
    'Name': ['Anil', 'Rahul', 'Priya', 'Kiran', 'Sneha',
             'Arjun', 'Ravi', 'Divya', 'Sai', 'Neha'],

    'Study_Hours': [2, 4, 5, 3, 6, 8, 2, 7, 5, 4],
    'Attendance': [60, 75, 80, 65, 90, 95, 55, 85, 80, 70],
    'Assignments': [50, 65, 75, 55, 85, 95, 45, 90, 70, 60],
    'Marks': [40, 55, 70, 45, 80, 95, 35, 90, 68, 52]
}

df = pd.DataFrame(data)


# 2. Understanding the Dataset
print("\n--- Dataset Overview ---")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())


# 3. Data Cleaning
print("\n--- Data Cleaning ---")

print("Missing Values:\n", df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()
df['Marks'] = df['Marks'].fillna(df['Marks'].median())


# 4. Statistical Analysis
print("\n--- Statistical Analysis ---")

print("Average Marks:", df['Marks'].mean())
print("Median Marks:", df['Marks'].median())
print("Highest Marks:", df['Marks'].max())
print("Lowest Marks:", df['Marks'].min())


# 5. Univariate Analysis

# Marks Distribution
plt.figure(figsize=(7, 4))
sns.histplot(df['Marks'], bins=5, kde=True)
plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Number of Students")
plt.show()

# Attendance Distribution
plt.figure(figsize=(7, 4))
sns.boxplot(x=df['Attendance'])
plt.title("Attendance Distribution")
plt.show()


# 6. Bivariate Analysis

# Study Hours vs Marks
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x='Study_Hours', y='Marks')
plt.title("Study Hours vs Marks")
plt.show()

# Attendance vs Marks
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x='Attendance', y='Marks')
plt.title("Attendance vs Marks")
plt.show()


# 7. Multivariate Analysis

# Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(
    df.select_dtypes(include='number').corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Student Performance Correlation")
plt.show()


# 8. Performance Analysis

df['Performance'] = pd.cut(
    df['Marks'],
    bins=[0, 50, 75, 100],
    labels=['Low', 'Medium', 'High'],
    include_lowest=True
)

print("\n--- Student Performance ---")
print(df[['Name', 'Marks', 'Performance']])


# 9. Final Results
print("\n--- Final Project Results ---")

print("Total Students:", len(df))
print("Average Marks:", round(df['Marks'].mean(), 2))

top_student = df.loc[df['Marks'].idxmax(), 'Name']
print("Top Performing Student:", top_student)

print("\nEDA Project Completed Successfully!")