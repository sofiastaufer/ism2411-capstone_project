"""
ISM2411 Capstone — Finance Analysis
Author: Sofia Staufer
Date: December 6th 

Business Questions:
  1. Does a lower credit score lead to an increase in loan interest rates?
  2. If a business has more employees, does it generate higher profits? 
  3. Which industry has the highest bank profits?
AI Disclosure:  Used ChatGPT for Python
syntax explanations and troubleshooting.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"  
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Data cleaning observations
# 30 missing application dates
# 128 missing regions 
# 91 missing credit scored 
# Loan Amount and profit a str instead of int

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: to be indentified, each loan needs an id
df = df.dropna(subset=["loan_id"])

# Parse application_date — coerce bad dates to NaT
# Readon: dates have invalid entries
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce", format="mixed")

# Fix loan_amount: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$" and ",", convert to float
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Keep negative profits
# Reason: negative profits highlight losses occuring by the bank

# Remove impossible employee values 
# Reason: a quantity of 9999 is a placeholder
df["employees"] = df["employees"].replace(9999, float("nan"))

# Keep missing credit scores as NaN 
# Reason: filling missing scores messes up overall numbers and analysis 

# Fill missing regions with Unknown
# Reason: keeps loans that are valid that have certain information missing
df["region"] = df["region"].fillna("Unknown")

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Remove duplicates
# Reason: affects the data to be incorrect
df = df.drop_duplicates()
print("Clean shape:", df.shape)
print(df.isnull().sum())
print(df["industry"].value_counts())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Credit score group ceation in order to compare average interest rates to different range credit scores
df["credit_score_group"] = pd.cut(df["credit_score"], bins=[0, 579, 669, 739, 850], labels=["Below 580", "580-669", "670-739", "740-850"])

# Create employee size groups to compare average interest rates to different sized businesses
df["employees_group"] = pd.cut(df["employees"], bins=[-1, 9, 49, 249, float("inf")], labels=["0-9", "10-49", "50-249", "250+"])

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

# bank profit by industry
print("\nBank profit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))

#average loan interest rate 
print("\nAverage interest rate:")
print(df["interest_rate"].mean())

#
print("\nLoan status counts:")
print(df["loan_status"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Does a lower credit score lead to an increase in loan interest rates?
# Calculate average interest rate by credit score group 
credit_analysis = df.groupby("credit_score_group", observed=True)["interest_rate"].mean()

print("\nAverage interest rate by credit score group:")
print(credit_analysis)

credit_analysis.plot(kind="bar", color="steelblue")
plt.title("Average Interest Rate by Credit Score Group")
plt.xlabel("Credit Score Group")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("credit_score_analysis.png")
plt.show()
# Finding: Business with lower credit scored tend to receive 
# higher interest rates, with an average of 15.09% for scores
# below 580 compared to 7.33% for scores between 740 and 850 

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# If a business has more employees, does it generate higher profits for the bank? 
employee_analysis = df.groupby("employees_group", observed=True)["profit"].mean()

print("\nAverage profit by employee size group:")
print(employee_analysis)

employee_analysis.plot(kind="bar", color="teal")
plt.title("Average Profit by Employee Size")
plt.xlabel("Number of Employees")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("employee_size_analysis.png")
plt.show()

# Finding: Businesses with 50-249 employees generate the highest 
# average profit of $286.27, while businesses with 250 or more 
# employees generate the largest average loss of $1,329.24

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Calculate total profit by industry
industry_analysis = df.groupby("industry")["profit"].sum().sort_values(ascending=False)
print("\nTotal profit by industry:")
print(industry_analysis)

industry_analysis.plot(kind="bar", color="orange")
plt.title("Total Bank Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("industry_analysis.png")
plt.show()

# Finding: Technology generates the highest total bank profit
# of $1,965,365.72, while restaurants generate the largest total 
# loss of $4,605,903.11

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
