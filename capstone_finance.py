"""
ISM2411 Capstone — Finance Analysis
Author: Sofia Staufer
Date: December 6th 

Business Questions:
  1. Does a lower credit score lead to an increase in loan interest rates?
  2. If a business has more employees, does it generate higher profits? 
  3. Which industry has the highest bank profits?
AI Disclosure: Used ChatGPT for Python syntax explanations and troubleshooting, 
as well as suggesting error fixes within the data and analysis code. It also 
assisted in sugessting chart formatting.  
"""

import pandas as pd
import matplotlib.pyplot as plt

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
# 91 missing credit scores
# Loan Amount and profit a str instead of int
# Misspelled industry names
# 40 duplicate rows


# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")
# lowercase letters and underscores make the column names easier to work with
# Drop rows missing essential identifiers
# Reason: to be identified, each loan needs an id to ensure that the data is accurate and not duplicated
df = df.dropna(subset=["loan_id"])

# Parse application_date — coerce bad dates to NaT
# Reason: dates have invalid entries and converting stops date-related errors
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce", format="mixed")

# Fix loan_amount: strip "$" and ",", convert to float
# allows for numerical analysis of loan amounts
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$" and ",", convert to float
# allows for numerical analysis of profits
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Keep negative profits
# Reason: negative profits highlight losses occurring by the bank 
# removing negatives would make the bank's profits way higher than they actually are.

# Remove impossible employee values 
# Reason: a quantity of 9999 is a placeholder, which prevents 
# unrealistic employee counts from being included in the analysis
df["employees"] = df["employees"].replace(9999, float("nan"))

# Keep missing credit scores as NaN 
# Reason: filling missing scores messes up overall numbers and analysis 

# Fill missing regions with Unknown
# Reason: keeps loans that are valid that have certain information missing
# also distorts relationships between regions and other variables, so it is better to keep them as unknown
df["region"] = df["region"].fillna("Unknown")

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
# misspelled industries prevent the same industry from being grouped in separate categories
# which helps to ensure accurate analysis of the data
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Remove duplicates
# Reason: affects the data to be incorrect, inflating loan counts and distorting proper profit calculations
df = df.drop_duplicates()
print("Clean shape:", df.shape)
print(df.isnull().sum())
print(df["industry"].value_counts())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Credit score group creation in order to compare average interest rates to different range credit scores
df["credit_score_group"] = pd.cut(df["credit_score"], bins=[0, 579, 669, 739, 850], labels=["Below 580", "580-669", "670-739", "740-850"])

# Group businesses by employee count to compare average bank profits 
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

# Count of loans by repayment status
print("\nLoan status counts:")
print(df["loan_status"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Does a lower credit score lead to an increase in loan interest rates?
# Calculate average interest rate by credit score group 
credit_analysis = df.groupby("credit_score_group", observed=True)["interest_rate"].mean()

print("\nAverage interest rate by credit score group:")
print(credit_analysis)

credit_analysis.plot(kind="bar", color="#8BA888")
plt.title("Average Interest Rate by Credit Score Group")
plt.xlabel("Credit Score Group")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/credit_score_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Business with lower credit scores tend to receive 
# higher interest rates, with an average of 15.09% for scores
# below 580, 7.33% for scores between 740 and 850, leading to a 
# difference of 7.76 percentage points between the two groups.
# A bank may charge higher interest rates to businesses with lower credit scores 
# so that way the loan is less risky for the bank, comepnsating for lending risks.
# Higher credit score businesses are more promising, leading to the lower
# interest rates.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# If a business has more employees, does it generate higher profits for the bank? 
employee_analysis = df.groupby("employees_group", observed=True)["profit"].mean()

print("\nAverage profit by employee size group:")
print(employee_analysis)

employee_analysis.plot(kind="bar", color=["#D88C9A" if x < 0 else "#8BA888" for x in employee_analysis])
plt.title("Average Profit by Employee Size")
plt.xlabel("Number of Employees")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.tight_layout()
plt.savefig("charts/employee_size_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Businesses with 50-249 employees generate the highest 
# average profit of $286.27, while businesses with 250 or more 
# employees generate the largest average loss of $1,329.24
# Larger businesses may not be more profitable for the bank despite
# commonly being more profitable for the business itself. Since a large 
# business had more employees typically, its more likely to take out a larger loan
# which is riskier for the bank, leading to larger losses. Loan sizes which are larger 
# are also more likley to cause losses for the bank. 

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which industry has the highest bank profits?
# Calculate total profit by industry
industry_analysis = df.groupby("industry")["profit"].sum().sort_values(ascending=False)
print("\nTotal profit by industry:")
print(industry_analysis)

industry_analysis.plot(kind="bar", color=["#D88C9A" if x < 0 else "#8BA888" for x in industry_analysis])
plt.title("Total Bank Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.ticklabel_format(style="plain", axis="y")
plt.tight_layout()
plt.savefig("charts/industry_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Technology generates the highest total bank profit
# of $1,965,365.72, while restaurants generate the largest total 
# loss of $4,605,903.11
# These differences matter to the bank because they highlight which 
# industries are more profitable and give more benefit to lend to. The bank 
# can adjust its lending strategy to focus on more profitable industries, 
# while being more cautious with industries that have a history of losses.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
