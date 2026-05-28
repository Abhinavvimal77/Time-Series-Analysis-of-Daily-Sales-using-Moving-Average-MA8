"""
================================================================================
TIME SERIES ANALYSIS OF DAILY SALES USING MOVING AVERAGE
================================================================================

TCS iON Industry Honour Course: Artificial Intelligence for Real-World Applications
Modular Assignment No. 8
Topic: Time Series Analysis

Author: AI Analysis System
Date: May 1, 2025

DESCRIPTION:
This Python script performs a comprehensive time series analysis of daily sales
data using moving average techniques. It includes data loading, statistical
analysis, moving average calculations, and professional visualizations.

================================================================================
REQUIREMENTS
================================================================================

Libraries needed:
- pandas (data manipulation)
- numpy (numerical computations)
- matplotlib (visualizations)

Install using:
pip install pandas numpy matplotlib

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: DATA LOADING AND PREPARATION
# ============================================================================

def load_sales_data():
    """
    Load the daily sales dataset from the assignment specification.
    
    Returns:
        pandas.DataFrame: DataFrame with Date and Sales columns
    """
    # Raw data from assignment specification
    data = {
        'Date': ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', 
                 '2025-01-05', '2025-01-06', '2025-01-07', '2025-01-08', 
                 '2025-01-09', '2025-01-10', '2025-01-11'],
        'Sales (Units)': [120, 135, 128, 140, 138, 142, 150, 155, 149, 160, 158]
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Convert Date column to datetime format
    df['Date'] = pd.to_datetime(df['Date'])
    
    return df


# ============================================================================
# SECTION 2: DATA VALIDATION AND CLEANING
# ============================================================================

def validate_data(df):
    """
    Validate the dataset for completeness and data quality.
    
    Parameters:
        df (pandas.DataFrame): Input DataFrame to validate
        
    Returns:
        dict: Validation results
    """
    validation_results = {
        'total_records': len(df),
        'missing_values': df.isnull().sum().sum(),
        'date_continuity': check_date_continuity(df),
        'data_types': str(df.dtypes.to_dict()),
        'sales_range': (df['Sales (Units)'].min(), df['Sales (Units)'].max())
    }
    
    return validation_results


def check_date_continuity(df):
    """
    Check if dates are consecutive with no gaps.
    
    Parameters:
        df (pandas.DataFrame): DataFrame with Date column
        
    Returns:
        bool: True if dates are continuous, False otherwise
    """
    date_diff = df['Date'].diff().dt.days
    # Check if all differences are 1 day (except first NaT)
    return (date_diff[1:] == 1).all()


# ============================================================================
# SECTION 3: STATISTICAL ANALYSIS
# ============================================================================

def calculate_descriptive_statistics(df):
    """
    Calculate descriptive statistics for the sales data.
    
    Parameters:
        df (pandas.DataFrame): Input DataFrame with sales data
        
    Returns:
        dict: Dictionary containing statistical measures
    """
    sales = df['Sales (Units)']
    
    statistics = {
        'Mean': sales.mean(),
        'Median': sales.median(),
        'Std Dev': sales.std(),
        'Variance': sales.var(),
        'Min': sales.min(),
        'Max': sales.max(),
        'Range': sales.max() - sales.min(),
        'Q1': sales.quantile(0.25),
        'Q3': sales.quantile(0.75),
        'IQR': sales.quantile(0.75) - sales.quantile(0.25)
    }
    
    return statistics


def print_statistics(df, statistics):
    """
    Print descriptive statistics in a formatted manner.
    
    Parameters:
        df (pandas.DataFrame): Input DataFrame
        statistics (dict): Dictionary of statistics
    """
    print("\n" + "="*70)
    print("TIME SERIES DATA WITH MOVING AVERAGES")
    print("="*70 + "\n")
    print(df.to_string(index=False))
    
    print("\n" + "="*70)
    print("DESCRIPTIVE STATISTICS")
    print("="*70 + "\n")
    
    for stat_name, stat_value in statistics.items():
        print(f"{stat_name:.<20} {stat_value:>10.2f}")
    
    print("\n" + "="*70)


# ============================================================================
# SECTION 4: MOVING AVERAGE CALCULATION
# ============================================================================

def calculate_moving_averages(df, window_3=3, window_5=5):
    """
    Calculate moving averages for the sales data.
    
    Parameters:
        df (pandas.DataFrame): Input DataFrame with sales data
        window_3 (int): Window size for 3-day moving average (default=3)
        window_5 (int): Window size for 5-day moving average (default=5)
        
    Returns:
        pandas.DataFrame: DataFrame with original data and moving averages
    """
    # Make a copy to avoid modifying the original
    df_with_ma = df.copy()
    
    # Calculate 3-day moving average
    # Using center=False means the average is aligned to the right
    df_with_ma['3-Day MA'] = df_with_ma['Sales (Units)'].rolling(
        window=window_3, 
        center=False
    ).mean()
    
    # Calculate 5-day moving average
    df_with_ma['5-Day MA'] = df_with_ma['Sales (Units)'].rolling(
        window=window_5, 
        center=False
    ).mean()
    
    return df_with_ma


def display_moving_averages(df_ma):
    """
    Display the moving average calculations with full precision.
    
    Parameters:
        df_ma (pandas.DataFrame): DataFrame with moving averages
    """
    print("\nMOVING AVERAGE CALCULATIONS\n")
    print("Formula: MA(t) = (Y(t) + Y(t-1) + ... + Y(t-n+1)) / n")
    print("where n = window size\n")
    
    # Display with full precision
    pd.set_option('display.float_format', '{:.2f}'.format)
    print(df_ma.to_string(index=False))


# ============================================================================
# SECTION 5: TREND ANALYSIS
# ============================================================================

def analyze_trends(df):
    """
    Perform trend analysis on the sales data.
    
    Parameters:
        df (pandas.DataFrame): Input DataFrame with sales data
        
    Returns:
        dict: Trend analysis results
    """
    sales = df['Sales (Units)'].values
    
    # Split into two halves
    midpoint = len(sales) // 2
    first_half = sales[:midpoint + 1]  # Jan 1-5 (5 values)
    second_half = sales[midpoint + 1:]  # Jan 6-11 (6 values)
    
    first_half_avg = first_half.mean()
    second_half_avg = second_half.mean()
    
    change = second_half_avg - first_half_avg
    percent_change = (change / first_half_avg) * 100
    
    trends = {
        'first_half_average': first_half_avg,
        'second_half_average': second_half_avg,
        'absolute_change': change,
        'percent_change': percent_change,
        'trend_direction': 'Upward' if change > 0 else 'Downward',
        'min_value': sales.min(),
        'max_value': sales.max(),
        'min_date': df.loc[sales.argmin(), 'Date'],
        'max_date': df.loc[sales.argmax(), 'Date']
    }
    
    return trends


def print_trend_analysis(trends):
    """
    Print trend analysis results in a formatted manner.
    
    Parameters:
        trends (dict): Dictionary containing trend analysis results
    """
    print("\n" + "="*70)
    print("TREND ANALYSIS")
    print("="*70 + "\n")
    
    print(f"First Half (Jan 1-5) Average  : {trends['first_half_average']:.2f} units")
    print(f"Second Half (Jan 6-11) Average: {trends['second_half_average']:.2f} units")
    print(f"Absolute Change               : {trends['absolute_change']:+.2f} units")
    print(f"Percentage Change             : {trends['percent_change']:+.1f}%")
    print(f"Trend Direction               : {trends['trend_direction']}")
    print(f"Minimum Sales                 : {trends['min_value']} units on {trends['min_date'].strftime('%Y-%m-%d')}")
    print(f"Maximum Sales                 : {trends['max_value']} units on {trends['max_date'].strftime('%Y-%m-%d')}")
    
    print("\n" + "="*70)


# ============================================================================
# SECTION 6: VISUALIZATION
# ============================================================================

def create_visualizations(df_ma, output_path='sales_analysis.png'):
    """
    Create a comprehensive 4-panel visualization of the time series analysis.
    
    Parameters:
        df_ma (pandas.DataFrame): DataFrame with sales and moving averages
        output_path (str): Path to save the visualization
    """
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Time Series Analysis of Daily Sales', fontsize=16, fontweight='bold', y=0.995)
    
    # Extract data for plotting
    dates = df_ma['Date']
    sales = df_ma['Sales (Units)']
    ma_3 = df_ma['3-Day MA']
    ma_5 = df_ma['5-Day MA']
    
    # ========== PLOT 1: Daily Sales Time Series ==========
    ax1 = axes[0, 0]
    ax1.plot(dates, sales, marker='o', linewidth=2, markersize=6, 
             color='#2E86AB', label='Daily Sales')
    ax1.set_title('Daily Sales Time Series', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Date', fontsize=10)
    ax1.set_ylabel('Sales (Units)', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best')
    ax1.tick_params(axis='x', rotation=45)
    
    # ========== PLOT 2: 3-Day Moving Average ==========
    ax2 = axes[0, 1]
    ax2.plot(dates, sales, marker='o', linewidth=2, markersize=5, 
             color='#A23B72', alpha=0.6, label='Daily Sales')
    ax2.plot(dates, ma_3, linewidth=2.5, color='#F18F01', label='3-Day MA')
    ax2.set_title('3-Day Moving Average Analysis', fontweight='bold', fontsize=12)
    ax2.set_xlabel('Date', fontsize=10)
    ax2.set_ylabel('Sales (Units)', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')
    ax2.tick_params(axis='x', rotation=45)
    
    # ========== PLOT 3: 5-Day Moving Average ==========
    ax3 = axes[1, 0]
    ax3.plot(dates, sales, marker='o', linewidth=2, markersize=5, 
             color='#A23B72', alpha=0.6, label='Daily Sales')
    ax3.plot(dates, ma_5, linewidth=2.5, color='#06A77D', label='5-Day MA')
    ax3.set_title('5-Day Moving Average Analysis', fontweight='bold', fontsize=12)
    ax3.set_xlabel('Date', fontsize=10)
    ax3.set_ylabel('Sales (Units)', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best')
    ax3.tick_params(axis='x', rotation=45)
    
    # ========== PLOT 4: Comparative Analysis ==========
    ax4 = axes[1, 1]
    ax4.plot(dates, sales, marker='o', linewidth=2, markersize=5, 
             color='#A23B72', alpha=0.7, label='Daily Sales')
    ax4.plot(dates, ma_3, linewidth=2, color='#F18F01', label='3-Day MA')
    ax4.plot(dates, ma_5, linewidth=2, color='#06A77D', label='5-Day MA')
    ax4.set_title('Comparative Analysis - All Moving Averages', fontweight='bold', fontsize=12)
    ax4.set_xlabel('Date', fontsize=10)
    ax4.set_ylabel('Sales (Units)', fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='best')
    ax4.tick_params(axis='x', rotation=45)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_path}")
    plt.close()


# ============================================================================
# SECTION 7: MOVING AVERAGE FORMULA VERIFICATION
# ============================================================================

def verify_moving_average_calculations(df):
    """
    Manually verify some moving average calculations to ensure accuracy.
    
    Parameters:
        df (pandas.DataFrame): DataFrame with sales data
    """
    print("\n" + "="*70)
    print("MOVING AVERAGE CALCULATION VERIFICATION")
    print("="*70 + "\n")
    
    sales = df['Sales (Units)'].values
    dates = df['Date'].dt.strftime('%Y-%m-%d').values
    
    # Verify 3-day MA for Jan 3
    print("3-DAY MOVING AVERAGE EXAMPLE (Jan 3):")
    jan1_sales = sales[0]  # 120
    jan2_sales = sales[1]  # 135
    jan3_sales = sales[2]  # 128
    ma3_jan3 = (jan3_sales + jan2_sales + jan1_sales) / 3
    print(f"  Formula: (128 + 135 + 120) / 3 = {ma3_jan3:.2f}")
    print(f"  Expected: 127.67\n")
    
    # Verify 5-day MA for Jan 5
    print("5-DAY MOVING AVERAGE EXAMPLE (Jan 5):")
    jan1 = sales[0]   # 120
    jan2 = sales[1]   # 135
    jan3 = sales[2]   # 128
    jan4 = sales[3]   # 140
    jan5 = sales[4]   # 138
    ma5_jan5 = (jan5 + jan4 + jan3 + jan2 + jan1) / 5
    print(f"  Formula: (138 + 140 + 128 + 135 + 120) / 5 = {ma5_jan5:.2f}")
    print(f"  Expected: 132.20\n")
    
    # Calculate all and show final values
    df_ma = calculate_moving_averages(df)
    print("FINAL VALUES (Jan 10-11):")
    print(f"  Jan 10 - Sales: {sales[9]}, 3-Day MA: {df_ma['3-Day MA'].iloc[9]:.2f}, 5-Day MA: {df_ma['5-Day MA'].iloc[9]:.2f}")
    print(f"  Jan 11 - Sales: {sales[10]}, 3-Day MA: {df_ma['3-Day MA'].iloc[10]:.2f}, 5-Day MA: {df_ma['5-Day MA'].iloc[10]:.2f}")
    print("\n" + "="*70)


# ============================================================================
# SECTION 8: MAIN EXECUTION FUNCTION
# ============================================================================

def main():
    """
    Main function to execute the complete time series analysis.
    """
    print("\n" + "="*70)
    print("TIME SERIES ANALYSIS: DAILY SALES MOVING AVERAGE")
    print("="*70)
    print("TCS iON Industry Honour Course - Modular Assignment 8")
    print("="*70)
    
    # Step 1: Load data
    print("\n[1/6] Loading sales data...")
    df = load_sales_data()
    print("✓ Data loaded successfully")
    
    # Step 2: Validate data
    print("\n[2/6] Validating data quality...")
    validation = validate_data(df)
    print(f"✓ Total records: {validation['total_records']}")
    print(f"✓ Missing values: {validation['missing_values']}")
    print(f"✓ Date continuity: {'Continuous' if validation['date_continuity'] else 'Gaps detected'}")
    
    # Step 3: Calculate statistics
    print("\n[3/6] Calculating descriptive statistics...")
    statistics = calculate_descriptive_statistics(df)
    print_statistics(df, statistics)
    
    # Step 4: Calculate moving averages
    print("\n[4/6] Calculating moving averages...")
    df_ma = calculate_moving_averages(df)
    display_moving_averages(df_ma)
    
    # Step 5: Trend analysis
    print("\n[5/6] Performing trend analysis...")
    trends = analyze_trends(df)
    print_trend_analysis(trends)
    
    # Step 6: Create visualizations
    print("\n[6/6] Creating visualizations...")
    create_visualizations(df_ma)
    
    # Step 7: Verify calculations
    verify_moving_average_calculations(df)
    
    # Step 8: Export data
    print("\n[BONUS] Exporting data to CSV...")
    csv_path = 'sales_analysis.csv'
    df_ma.to_csv(csv_path, index=False)
    print(f"✓ Data exported to: {csv_path}")
    
    # Final summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\n✓ Upward trend identified: +{trends['absolute_change']:.2f} units (+{trends['percent_change']:.1f}%)")
    print(f"✓ Moving averages successfully smoothed daily fluctuations")
    print(f"✓ Visualizations and data exports ready for reporting")
    print("\n" + "="*70 + "\n")
    
    return df_ma, statistics, trends


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    """
    Execute the analysis when script is run directly.
    """
    df_results, stats, trend_data = main()
    
    # You can now use df_results, stats, and trend_data for further analysis
    # Example: print(df_results)
    # Example: print(stats)
    # Example: print(trend_data)

