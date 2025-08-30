import pandas as pd

# Load the dataset
df = pd.read_csv('heart.csv')

# --- Step 1: Check for Missing Values ---
print("Checking for missing values...")
missing_values = df.isnull().sum()
if missing_values.sum() == 0:
    print("No missing values found in the dataset.")
else:
    print("Missing values found:")
    print(missing_values)
    # For simplicity, we will drop rows with any missing values.
    # An alternative is to impute them, but this is a simple, effective method.
    df = df.dropna()
    print(f"\nMissing value rows removed. New dataset size: {len(df)} rows")

# --- Step 2: Outlier Detection and Removal using IQR method ---
print("\n--- Outlier Removal ---")
numerical_vars = ['trestbps', 'chol']
cleaned_df = df.copy()

for var in numerical_vars:
    # Calculate Q1, Q3, and IQR
    Q1 = cleaned_df[var].quantile(0.25)
    Q3 = cleaned_df[var].quantile(0.75)
    IQR = Q3 - Q1
    
    # Define bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Identify outliers
    outliers = cleaned_df[(cleaned_df[var] < lower_bound) | (cleaned_df[var] > upper_bound)]
    num_outliers = len(outliers)
    
    print(f"\nFor variable '{var}':")
    print(f"  Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")
    print(f"  Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
    print(f"  Number of outliers found: {num_outliers}")
    
    # Remove outliers
    cleaned_df = cleaned_df[(cleaned_df[var] >= lower_bound) & (cleaned_df[var] <= upper_bound)]

print("\nOutlier removal complete.")
print(f"Original dataset size: {len(df)} rows")
print(f"Cleaned dataset size: {len(cleaned_df)} rows")

# Save the cleaned dataset to a new CSV file
cleaned_df.to_csv('heart_cleaned.csv', index=False)
print("\nCleaned data saved to 'heart_cleaned.csv'.")