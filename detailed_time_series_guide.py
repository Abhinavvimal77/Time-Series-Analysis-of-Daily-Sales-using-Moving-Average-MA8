"""
================================================================================
DETAILED TIME SERIES ANALYSIS GUIDE - STEP BY STEP IMPLEMENTATION
================================================================================

This file provides a detailed, step-by-step implementation guide for the
time series analysis of daily sales data using moving averages.

Each section is independent and can be run separately for learning purposes.

================================================================================
"""

# ============================================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================================

"""
Before starting the analysis, we need to import the necessary libraries:
- pandas: For data manipulation and calculations
- numpy: For numerical operations
- matplotlib: For creating visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime


# ============================================================================
# STEP 2: CREATE THE DATASET
# ============================================================================

"""
The dataset contains 11 days of daily sales data from January 1-11, 2025.
Source: Modular Assignment 8 specification

Structure:
- Date: The calendar date
- Sales (Units): Number of units sold that day
"""

# Method 1: Using a dictionary
sales_data = {
    'Date': ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', 
             '2025-01-05', '2025-01-06', '2025-01-07', '2025-01-08', 
             '2025-01-09', '2025-01-10', '2025-01-11'],
    'Sales (Units)': [120, 135, 128, 140, 138, 142, 150, 155, 149, 160, 158]
}

# Create a pandas DataFrame
df = pd.DataFrame(sales_data)

# Convert date strings to datetime objects for proper time series handling
df['Date'] = pd.to_datetime(df['Date'])

print("DATASET OVERVIEW:")
print(df)
print(f"\nDataset shape: {df.shape}")
print(f"Data types:\n{df.dtypes}")


# ============================================================================
# STEP 3: DATA VALIDATION AND EXPLORATION
# ============================================================================

"""
Before analysis, we need to verify data quality and consistency.
"""

# Check for missing values
print("\n" + "="*70)
print("DATA VALIDATION")
print("="*70)
print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"Total records: {len(df)}")

# Verify dates are consecutive
date_differences = df['Date'].diff().dt.days
print(f"\nDate continuity check:")
print(f"All dates consecutive: {(date_differences[1:] == 1).all()}")

# Basic statistics
print(f"\nBasic Statistics:")
print(f"Min sales: {df['Sales (Units)'].min()} units")
print(f"Max sales: {df['Sales (Units)'].max()} units")
print(f"Mean sales: {df['Sales (Units)'].mean():.2f} units")
print(f"Median sales: {df['Sales (Units)'].median():.2f} units")
print(f"Std Dev: {df['Sales (Units)'].std():.2f} units")


# ============================================================================
# STEP 4: DESCRIPTIVE STATISTICS
# ============================================================================

"""
Calculate and display comprehensive descriptive statistics.
These statistics describe the central tendency and spread of the data.
"""

sales = df['Sales (Units)']

# Calculate statistics
mean = sales.mean()
median = sales.median()
std_dev = sales.std()
variance = sales.var()
minimum = sales.min()
maximum = sales.max()
range_val = maximum - minimum
q1 = sales.quantile(0.25)  # 25th percentile
q3 = sales.quantile(0.75)  # 75th percentile
iqr = q3 - q1  # Interquartile range

print("\n" + "="*70)
print("COMPREHENSIVE DESCRIPTIVE STATISTICS")
print("="*70)
print(f"Mean (Average)          : {mean:.2f} units")
print(f"Median (Middle value)   : {median:.2f} units")
print(f"Standard Deviation      : {std_dev:.2f} units")
print(f"Variance                : {variance:.2f}")
print(f"Minimum Value           : {minimum} units")
print(f"Maximum Value           : {maximum} units")
print(f"Range (Max - Min)       : {range_val} units")
print(f"First Quartile (Q1)     : {q1:.2f} units")
print(f"Third Quartile (Q3)     : {q3:.2f} units")
print(f"Interquartile Range     : {iqr:.2f} units")

# Coefficient of Variation (CV)
cv = (std_dev / mean) * 100
print(f"Coefficient of Variation: {cv:.2f}%")


# ============================================================================
# STEP 5: MOVING AVERAGE - CONCEPT AND THEORY
# ============================================================================

"""
MOVING AVERAGE CONCEPT:
A moving average is a technique to smooth time series data by calculating
the average of a fixed number of consecutive observations.

FORMULA:
MA(t) = (Y(t) + Y(t-1) + Y(t-2) + ... + Y(t-n+1)) / n

Where:
- MA(t) = Moving average at time t
- Y(i) = Sales value at time i
- n = Window size (number of periods)

EXAMPLE - 3-DAY MOVING AVERAGE for January 3:
MA(Jan 3) = (Sales_Jan3 + Sales_Jan2 + Sales_Jan1) / 3
MA(Jan 3) = (128 + 135 + 120) / 3
MA(Jan 3) = 383 / 3
MA(Jan 3) = 127.67

ADVANTAGES:
1. Reduces daily noise/fluctuations
2. Reveals underlying trends
3. Simple to understand and calculate
4. Effective for short-term forecasting

DISADVANTAGES:
1. Lags behind actual trend changes
2. Not suitable for data with seasonal patterns
3. Loses data points at the beginning (for n days)
"""

print("\n" + "="*70)
print("MOVING AVERAGE THEORY & IMPLEMENTATION")
print("="*70)


# ============================================================================
# STEP 6: CALCULATE 3-DAY MOVING AVERAGE
# ============================================================================

"""
The 3-day moving average uses a rolling window of 3 days.
This provides moderate smoothing while remaining responsive to changes.
"""

print("\n" + "="*70)
print("3-DAY MOVING AVERAGE CALCULATION")
print("="*70)

# Method 1: Using pandas rolling() function (RECOMMENDED)
df['3-Day MA'] = df['Sales (Units)'].rolling(window=3, center=False).mean()

# Display the results
print("\nUsing pandas rolling() method:")
print(df[['Date', 'Sales (Units)', '3-Day MA']])

print("\nINTERPRETATION:")
print("- First 2 rows show NaN (Not a Number) because we don't have enough")
print("  prior data to calculate the 3-day average")
print("- Starting from row 3 (Jan 3), we have complete 3-day averages")

# Manual verification for a specific date
print("\nMANUAL VERIFICATION - January 3:")
jan1 = 120
jan2 = 135
jan3 = 128
ma3_jan3 = (jan3 + jan2 + jan1) / 3
print(f"MA(Jan 3) = ({jan3} + {jan2} + {jan1}) / 3 = {ma3_jan3:.2f}")
print(f"Pandas result: {df['3-Day MA'].iloc[2]:.2f}")
print(f"Match: {abs(ma3_jan3 - df['3-Day MA'].iloc[2]) < 0.01}")


# ============================================================================
# STEP 7: CALCULATE 5-DAY MOVING AVERAGE
# ============================================================================

"""
The 5-day moving average uses a rolling window of 5 days.
This provides stronger smoothing, making trends more apparent.
"""

print("\n" + "="*70)
print("5-DAY MOVING AVERAGE CALCULATION")
print("="*70)

# Using pandas rolling() function
df['5-Day MA'] = df['Sales (Units)'].rolling(window=5, center=False).mean()

# Display the results
print("\nUsing pandas rolling() method:")
print(df[['Date', 'Sales (Units)', '5-Day MA']])

print("\nINTERPRETATION:")
print("- First 4 rows show NaN because we need 5 days of data")
print("- Starting from row 5 (Jan 5), we have complete 5-day averages")
print("- The 5-day MA is smoother than 3-day MA (more data points averaged)")

# Manual verification for a specific date
print("\nMANUAL VERIFICATION - January 5:")
jan1 = 120
jan2 = 135
jan3 = 128
jan4 = 140
jan5 = 138
ma5_jan5 = (jan5 + jan4 + jan3 + jan2 + jan1) / 5
print(f"MA(Jan 5) = ({jan5} + {jan4} + {jan3} + {jan2} + {jan1}) / 5")
print(f"MA(Jan 5) = 661 / 5 = {ma5_jan5:.2f}")
print(f"Pandas result: {df['5-Day MA'].iloc[4]:.2f}")
print(f"Match: {abs(ma5_jan5 - df['5-Day MA'].iloc[4]) < 0.01}")


# ============================================================================
# STEP 8: COMPLETE DATASET WITH MOVING AVERAGES
# ============================================================================

"""
Display the complete dataset with all three series.
"""

print("\n" + "="*70)
print("COMPLETE DATASET: SALES AND MOVING AVERAGES")
print("="*70)
print("\n(NaN = Not enough data to calculate; displayed as — in reports)\n")

# Create a clean display
display_df = df.copy()
display_df['Date_str'] = display_df['Date'].dt.strftime('%Y-%m-%d')
display_df = display_df[['Date_str', 'Sales (Units)', '3-Day MA', '5-Day MA']]
display_df.columns = ['Date', 'Sales (Units)', '3-Day MA', '5-Day MA']

print(display_df.to_string(index=False))


# ============================================================================
# STEP 9: SMOOTHING EFFECT ANALYSIS
# ============================================================================

"""
Analyze how moving averages reduce volatility in the data.
"""

print("\n" + "="*70)
print("SMOOTHING EFFECT ANALYSIS")
print("="*70)

# Calculate differences (day-to-day changes)
daily_diff = df['Sales (Units)'].diff().abs().mean()
ma3_diff = df['3-Day MA'].diff().abs().mean()
ma5_diff = df['5-Day MA'].diff().abs().mean()

print(f"\nAverage absolute daily change:")
print(f"  Raw sales data    : {daily_diff:.2f} units/day")
print(f"  3-Day MA          : {ma3_diff:.2f} units/day")
print(f"  5-Day MA          : {ma5_diff:.2f} units/day")

print(f"\nSmoothing reduction:")
print(f"  3-Day MA reduces volatility by {((daily_diff - ma3_diff) / daily_diff * 100):.1f}%")
print(f"  5-Day MA reduces volatility by {((daily_diff - ma5_diff) / daily_diff * 100):.1f}%")

print("\nINTERPRETATION:")
print("The larger the reduction, the more the smoothing effect.")
print("The 5-day MA provides stronger smoothing than the 3-day MA.")


# ============================================================================
# STEP 10: TREND ANALYSIS
# ============================================================================

"""
Identify and analyze the underlying trend in the data.
"""

print("\n" + "="*70)
print("TREND ANALYSIS")
print("="*70)

# Split data into two periods
mid_point = len(df) // 2
first_half = df['Sales (Units)'][:mid_point + 1]  # Jan 1-5 (5 days)
second_half = df['Sales (Units)'][mid_point + 1:]  # Jan 6-11 (6 days)

first_half_avg = first_half.mean()
second_half_avg = second_half.mean()
absolute_change = second_half_avg - first_half_avg
percent_change = (absolute_change / first_half_avg) * 100

print(f"\nPeriod Comparison:")
print(f"  First half (Jan 1-5)  average : {first_half_avg:.2f} units")
print(f"  Second half (Jan 6-11) average: {second_half_avg:.2f} units")
print(f"  Absolute change               : {absolute_change:+.2f} units")
print(f"  Percentage change             : {percent_change:+.1f}%")
print(f"  Trend direction               : {'UPWARD ↑' if absolute_change > 0 else 'DOWNWARD ↓'}")

# Min/Max analysis
min_idx = df['Sales (Units)'].idxmin()
max_idx = df['Sales (Units)'].idxmax()
print(f"\nExtreme Values:")
print(f"  Minimum: {df.loc[min_idx, 'Sales (Units)']} units on {df.loc[min_idx, 'Date'].strftime('%Y-%m-%d')}")
print(f"  Maximum: {df.loc[max_idx, 'Sales (Units)']} units on {df.loc[max_idx, 'Date'].strftime('%Y-%m-%d')}")
print(f"  Range: {df['Sales (Units)'].max() - df['Sales (Units)'].min()} units")

# Last values (most recent trend)
print(f"\nRecent Trend (Last 3 days):")
last_3_days = df['Sales (Units)'].tail(3)
for i, val in enumerate(last_3_days.values):
    date = df['Date'].iloc[-3+i].strftime('%Y-%m-%d')
    print(f"  Jan {10+i}: {val} units")
    if i < len(last_3_days) - 1:
        next_val = last_3_days.values[i+1]
        change = next_val - val
        print(f"    Change: {change:+d} units")


# ============================================================================
# STEP 11: DETAILED MOVING AVERAGE CALCULATION BREAKDOWN
# ============================================================================

"""
Show detailed calculation for each moving average value.
"""

print("\n" + "="*70)
print("DETAILED MOVING AVERAGE CALCULATIONS")
print("="*70)

sales_values = df['Sales (Units)'].values
dates = df['Date'].dt.strftime('%Y-%m-%d').values

print("\n3-DAY MOVING AVERAGE:")
print("-" * 70)
for i in range(len(sales_values)):
    if i < 2:
        print(f"{dates[i]}: Insufficient data (need 3 days)")
    else:
        values = sales_values[i-2:i+1]
        ma = values.mean()
        calc_str = f"({values[0]} + {values[1]} + {values[2]}) / 3"
        print(f"{dates[i]}: {calc_str} = {ma:.2f}")

print("\n5-DAY MOVING AVERAGE:")
print("-" * 70)
for i in range(len(sales_values)):
    if i < 4:
        print(f"{dates[i]}: Insufficient data (need 5 days)")
    else:
        values = sales_values[i-4:i+1]
        ma = values.mean()
        calc_str = f"({values[0]} + {values[1]} + {values[2]} + {values[3]} + {values[4]}) / 5"
        print(f"{dates[i]}: {calc_str} = {ma:.2f}")


# ============================================================================
# STEP 12: CREATE VISUALIZATIONS
# ============================================================================

"""
Create comprehensive visualizations of the analysis.
"""

print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

# Create figure with 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Time Series Analysis of Daily Sales', fontsize=16, fontweight='bold')

# Plot 1: Daily Sales
ax = axes[0, 0]
ax.plot(df['Date'], df['Sales (Units)'], marker='o', linewidth=2, markersize=6, color='#2E86AB')
ax.set_title('Daily Sales Time Series', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Sales (Units)')
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)

# Plot 2: Sales with 3-Day MA
ax = axes[0, 1]
ax.plot(df['Date'], df['Sales (Units)'], marker='o', linewidth=1, markersize=5, 
        color='#A23B72', alpha=0.6, label='Daily Sales')
ax.plot(df['Date'], df['3-Day MA'], linewidth=2.5, color='#F18F01', label='3-Day MA')
ax.set_title('3-Day Moving Average Analysis', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Sales (Units)')
ax.grid(True, alpha=0.3)
ax.legend(loc='best')
ax.tick_params(axis='x', rotation=45)

# Plot 3: Sales with 5-Day MA
ax = axes[1, 0]
ax.plot(df['Date'], df['Sales (Units)'], marker='o', linewidth=1, markersize=5, 
        color='#A23B72', alpha=0.6, label='Daily Sales')
ax.plot(df['Date'], df['5-Day MA'], linewidth=2.5, color='#06A77D', label='5-Day MA')
ax.set_title('5-Day Moving Average Analysis', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Sales (Units)')
ax.grid(True, alpha=0.3)
ax.legend(loc='best')
ax.tick_params(axis='x', rotation=45)

# Plot 4: All combined
ax = axes[1, 1]
ax.plot(df['Date'], df['Sales (Units)'], marker='o', linewidth=2, markersize=5, 
        color='#A23B72', alpha=0.7, label='Daily Sales')
ax.plot(df['Date'], df['3-Day MA'], linewidth=2, color='#F18F01', label='3-Day MA')
ax.plot(df['Date'], df['5-Day MA'], linewidth=2, color='#06A77D', label='5-Day MA')
ax.set_title('Comparative Analysis - All Moving Averages', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Sales (Units)')
ax.grid(True, alpha=0.3)
ax.legend(loc='best')
ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('sales_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved to: sales_analysis.png")
plt.show()


# ============================================================================
# STEP 13: BUSINESS INSIGHTS AND RECOMMENDATIONS
# ============================================================================

"""
Extract actionable business insights from the analysis.
"""

print("\n" + "="*70)
print("BUSINESS INSIGHTS & RECOMMENDATIONS")
print("="*70)

print("\n1. SALES TREND:")
if percent_change > 0:
    print(f"   ✓ Positive upward trend: Sales increased by {percent_change:.1f}%")
    print(f"   ✓ Daily average increased by {absolute_change:.2f} units")
    print(f"   ✓ This suggests growing customer demand")
else:
    print(f"   ✗ Negative downward trend: Sales decreased by {abs(percent_change):.1f}%")

print("\n2. INVENTORY MANAGEMENT:")
print(f"   ✓ Current sales level: {df['Sales (Units)'].iloc[-1]} units (latest)")
print(f"   ✓ 5-day average: {df['5-Day MA'].iloc[-1]:.2f} units")
print(f"   → Recommendation: Stock inventory for 155-160 units daily")

print("\n3. STAFFING DECISIONS:")
print(f"   ✓ Peak sales day: {df['Sales (Units)'].max()} units")
print(f"   ✓ Minimum sales day: {df['Sales (Units)'].min()} units")
print(f"   → Recommendation: Plan flexible staffing for variable demand")

print("\n4. FORECASTING:")
print(f"   ✓ Based on upward trend, future sales likely to continue at ~155-160 units")
print(f"   ✓ Moving average shows stable trend in last 3 days")
print(f"   → Recommendation: Prepare for sustained elevated demand")


# ============================================================================
# STEP 14: EXPORT DATA
# ============================================================================

"""
Export the analyzed data to a CSV file for further use.
"""

print("\n" + "="*70)
print("EXPORTING DATA")
print("="*70)

# Save to CSV
csv_filename = 'sales_analysis.csv'
df.to_csv(csv_filename, index=False)
print(f"\n✓ Data exported to: {csv_filename}")

# Display sample of exported data
print("\nExported Data Structure:")
print(df.head())


# ============================================================================
# STEP 15: COMPLETE SUMMARY
# ============================================================================

"""
Final summary of the complete analysis.
"""

print("\n" + "="*70)
print("ANALYSIS SUMMARY")
print("="*70)

print(f"""
Dataset Overview:
  • Period: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')} (11 days)
  • Total sales: {df['Sales (Units)'].sum()} units
  • Average daily sales: {df['Sales (Units)'].mean():.2f} units
  • Volatility (Std Dev): {df['Sales (Units)'].std():.2f} units

Trend Analysis:
  • Direction: {'Upward ↑' if percent_change > 0 else 'Downward ↓'}
  • Growth rate: {percent_change:+.1f}% (from {first_half_avg:.2f} to {second_half_avg:.2f} units)
  • Peak sales: {df['Sales (Units)'].max()} units on {df.loc[df['Sales (Units)'].idxmax(), 'Date'].strftime('%Y-%m-%d')}
  • Lowest sales: {df['Sales (Units)'].min()} units on {df.loc[df['Sales (Units)'].idxmin(), 'Date'].strftime('%Y-%m-%d')}

Moving Average Performance:
  • 3-Day MA: Moderate smoothing, responsive to changes
  • 5-Day MA: Strong smoothing, clearest trend indication
  • Volatility reduction: {((daily_diff - ma5_diff) / daily_diff * 100):.1f}% (5-day MA)

Deliverables Created:
  ✓ Statistical analysis (descriptive statistics)
  ✓ Moving average calculations (3-day and 5-day)
  ✓ Visualizations (4-panel dashboard)
  ✓ Trend analysis (upward trend identified)
  ✓ Business recommendations (inventory, staffing)
  ✓ Data export (CSV file)
""")

print("="*70)
print("END OF ANALYSIS")
print("="*70)

