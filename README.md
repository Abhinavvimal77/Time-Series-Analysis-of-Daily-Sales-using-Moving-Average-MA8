# 📊 Time Series Analysis of Daily Sales using Moving Average

## 📌 Overview

This project performs **time series analysis on daily retail sales data** using **moving average techniques** to identify trends and support business decision-making.

The dataset consists of **11 days of sales data (Jan 1–11, 2025)**, and the analysis focuses on smoothing fluctuations to reveal the underlying sales pattern.

---

## 🎯 Objectives

* Analyze daily sales data
* Apply **3-day and 5-day moving averages**
* Visualize trends using graphs
* Identify patterns and business insights

---

## 📂 Dataset

* **Type:** Time Series
* **Duration:** 11 days
* **Metric:** Daily sales (units)
* **Range:** 120 – 160 units

---

## ⚙️ Methodology

### 1. Data Preparation

* Converted data into time series format
* Checked for missing values and consistency

### 2. Statistical Analysis

* Mean: 143.18 units
* Median: 142 units
* Std Dev: 12.63 units

### 3. Moving Averages

* **3-Day MA:** Responsive, captures short-term trends
* **5-Day MA:** Smoother, shows long-term trend

### 4. Visualization

* Line plots of:

  * Raw sales
  * 3-Day MA
  * 5-Day MA
* Combined dashboard for comparison

---

## 📈 Key Insights

* Sales show a **clear upward trend (+15.2%)**
* Stabilized around **155–160 units** in later days
* Moving averages effectively reduce noise

---

## 💼 Business Recommendations

* 📦 Increase inventory (target: 155–160 units/day)
* 👥 Adjust staffing for higher demand
* 📊 Use moving averages for short-term forecasting

---

## ⚠️ Limitations

* Small dataset (11 days)
* No seasonal patterns captured
* Moving averages lag behind real changes

---

## 🚀 Future Improvements

* Use **SARIMA / ARIMA models**
* Collect longer duration data
* Apply advanced models (LSTM, Prophet)

---

## 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib

---

## 📊 Output

* CSV file with moving averages
* Visualization graphs
* Trend analysis report

---

## 👨‍🎓 Author

**Abhinav M**
M.Sc Statistics – Data Science
Vishwakarma University, Pune

---

## ⭐ Conclusion

Moving average is a simple yet powerful technique for **trend detection and forecasting**. This project demonstrates how basic statistical methods can generate meaningful insights for real-world business decisions.
