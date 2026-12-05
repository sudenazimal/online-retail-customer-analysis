
# Online Retail Customer Analysis

An end-to-end data science project on the **Online Retail II** dataset, covering data cleaning, customer behavior analysis, customer segmentation, and churn prediction.

> **Status:** In progress. Data cleaning, EDA, RFM analysis, and K-Means preprocessing are completed. Selecting the optimal number of clusters and fitting K-Means are the next steps, followed by XGBoost churn prediction.

---

## Project Goals

The goal of this project is to understand customer purchasing behavior and identify patterns that can support better business decisions.

The project follows five main stages:

1. **Clean** raw transaction data and prepare it for analysis.
2. **Explore** sales trends, product performance, countries, and customer spending.
3. **Analyze** customer behavior using RFM (Recency, Frequency, Monetary).
4. **Segment** customers using K-Means clustering.
5. **Predict** customer churn using XGBoost.

## Dataset

- **Source:** [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- **Size:** 1,067,371 rows × 8 columns
- **Period:** December 2009 – December 2011
- **Columns:** `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`

## Tech Stack

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost

---

## Progress

| Step | Status |
|---|---|
| 1. Data cleaning | Completed |
| 2. Exploratory data analysis | Completed |
| 3. RFM analysis | Completed |
| 4. K-Means clustering | In progress – preprocessing completed |
| 5. XGBoost churn prediction | Planned |

---

## 1. Data Cleaning

The initial dataset was inspected to understand its structure and identify data quality issues before performing customer-level analysis.

The inspection included:

- Dataset dimensions and column information
- Missing value analysis
- Duplicate record detection
- Descriptive statistics
- Investigation of negative and zero values in `Quantity` and `Price`
- Identification of cancelled invoices

Each issue was handled according to its meaning and potential impact on the analysis, rather than simply removing every unusual record.

### Data Cleaning Decisions

| Problem | Count | Action | Why |
|---|---:|---|---|
| Duplicate rows | 34,335 | Removed | Duplicate records do not provide additional information and may distort transaction totals. |
| Missing `Customer ID` | 243,007 | Removed | Customer-level analysis requires an identifiable customer. |
| Missing `Description` | 4,382 | Removed | Product information is incomplete. |
| Cancelled invoices (`Invoice` starts with `C`) | 19,494 | Separated (`df_cancelled`) | Cancelled transactions should not be treated as regular sales, but may be useful for separate analysis. |
| Negative `Quantity` on normal invoices | – | Excluded from cleaned sales data | Negative quantities should not be mixed with regular sales transactions. |
| Negative `Price` | 5 | Removed | Negative prices are not suitable for regular sales calculations. |
| `Price` = 0 | 6,202 | Removed | Zero-price transactions do not contribute meaningful monetary value. |

Cancelled transactions were retained separately in `df_cancelled` instead of being permanently discarded.

### Feature Engineering

A new column, `TotalPrice`, was created:

\[
TotalPrice = Quantity \times Price
\]

This represents the total value of each transaction line and is used in subsequent sales and customer spending analyses.

After cleaning, **779,425 transactions** remained, with no missing values or duplicate records.

---

## 2. Exploratory Data Analysis (EDA)

EDA was performed to understand sales patterns, product performance, country-level revenue, and customer purchasing behavior.

### 2.1 Monthly Sales Trend

Monthly sales were calculated by aggregating `TotalPrice` based on transaction dates.

Sales peaked in November in both 2010 and 2011. This may be related to pre-Christmas shopping activity.

This observation is also relevant to Recency analysis, since purchasing behavior may be influenced by seasonality.

*Note: December 2011 is only partially represented because the dataset ends on December 9, 2011.*


![Monthly Sales Trend](images/monthly-sales.png)

### 2.2 Top 10 Best-Selling Products

Products were ranked according to total quantity sold.

`StockCode` was used as the product identifier instead of `Description`, since product descriptions may contain inconsistencies.

The most frequently occurring description was associated with each stock code for visualization.

![Top 10 Products](images/top-products.png)

### 2.3 Top 10 Countries by Sales

Total sales were aggregated by country to identify the most important markets by revenue.

The United Kingdom accounts for the largest share of sales, followed by countries including EIRE, the Netherlands, Germany, and France.

![Top 10 Countries](images/top-countries.png)

### 2.4 Customer Spending Distribution

Total spending was calculated for each customer by grouping transactions using `Customer ID`.

A logarithmic axis was applied to visualize the highly skewed customer spending distribution.

![Customer Spending Distribution](images/customer-spending.png)

### 2.5 Outlier Analysis

The Interquartile Range (IQR) method was used to identify customers with unusually high total spending.

The calculation is based on:

\[
IQR = Q3 - Q1
\]

\[
Lower\ Bound = Q1 - 1.5 \times IQR
\]

\[
Upper\ Bound = Q3 + 1.5 \times IQR
\]

**Results:**

| Metric | Value |
|---|---:|
| Q1 | £342.28 |
| Q3 | £2,248.305 |
| IQR | £1,906.025 |
| Lower Bound | -£2,516.76 |
| Upper Bound | £5,107.34 |
| Identified Outliers | 633 |

All 633 identified outliers were above the upper bound.

![Customer Spending Outliers](images/customer-spending-boxplot.png)

**Analytical Decision**

These customers were not automatically removed from the dataset.

Their unusually high spending may indicate bulk purchasing or wholesale behavior. However, high spending alone does not confirm that a customer is a wholesaler.

Therefore, the 633 customers were flagged for separate analysis using an `IsWholesale` indicator.

This is an analytical assumption based on spending behavior, not a verified customer classification.

---

## 3. RFM Analysis

RFM analysis was implemented to summarize customer purchasing behavior using three metrics:

| Metric | Description |
|---|---|
| **Recency** | How recently a customer made a purchase |
| **Frequency** | How frequently a customer makes purchases |
| **Monetary** | How much a customer spends in total |

The purpose was to transform transaction-level data into a customer-level dataset, with one row per customer.

### 3.1 Recency

Recency was calculated as the number of days between each customer's most recent purchase and the latest transaction date in the dataset.

The reference date was:

`2011-12-09 12:50:00`

The latest transaction date was used instead of today's date because the dataset contains historical transactions from 2009–2011.

### 3.2 Frequency

Frequency was calculated using the number of unique invoices (`nunique()`).

This approach was preferred over counting transaction rows because a single invoice may contain multiple product lines.

### 3.3 Monetary

Monetary represents the total spending of each customer, calculated by summing `TotalPrice` for each `Customer ID`.

### 3.4 RFM Dataset

The three metrics were merged into a single customer-level DataFrame named `rfm`.

The resulting dataset contains **5,878 customers**.

| Column | Description |
|---|---|
| Customer ID | Unique customer identifier |
| Recency | Days since the latest purchase |
| Frequency | Number of unique invoices |
| Monetary | Total customer spending |

An initial descriptive churn indicator was also created using `Recency > 90`.

### Choosing the Churn Threshold

Different inactivity thresholds were examined to understand how the definition of churn affects the customer distribution.

| Threshold | Inactive Customers | Rate |
|---|---:|---:|
| 60 days | 3,456 | 58.8% |
| **90 days** | **2,985** | **50.8%** |
| 120 days | 2,755 | 46.9% |

A 90-day threshold was selected for the initial descriptive analysis, resulting in a relatively balanced class distribution.

> **Important:** This `Churn` column is only an indicator of current inactivity. Since it is derived directly from Recency, using the same Recency measurement as a predictive feature would cause data leakage. The final XGBoost target will be created using a time-based approach, with historical features and a future 90-day observation window.

![Initial RFM Distributions](images/rfm-distributions.png)

---

## 4. Potential Wholesale Customer Analysis

The IQR method identified 633 customers with unusually high Monetary values.

Instead of removing these customers, an `IsWholesale` flag was added to the RFM dataset.

This flag identifies customers whose Monetary values exceed the IQR upper bound.

### Customer Distribution

| Customer Group | Number of Customers |
|---|---:|
| Regular Customers | 5,245 |
| Potential Wholesale Customers | 633 |
| Total Customers | 5,878 |

**Analytical Decision**

The primary customer segmentation model will focus on regular customers.

Potential wholesale customers will be retained separately for further investigation.

This approach prevents unusually high spending values from dominating the regular customer segmentation process while preserving potentially valuable customer information.

The wholesale classification is an analytical assumption based on spending behavior, not a verified business classification.

Separating these customers also reduced the skewness of the RFM variables.

| Variable | All Customers | Regular Customers |
|---|---:|---:|
| Monetary | 25.07 | 1.46 |
| Frequency | 12.64 | 4.57 |
| Recency | 0.89 | 0.76 |

![Regular Customer Distributions](images/regular-customer-distributions.png)

---

## 5. RFM Preprocessing for K-Means

Before applying K-Means, the distributions and numerical ranges of RFM metrics were investigated to determine suitable preprocessing techniques.

The main objective was to reduce skewness and ensure that no single feature dominates the distance calculations.

### 5.1 Initial Skewness Analysis

The initial skewness values for all customers were:

| Variable | Skewness |
|---|---:|
| Monetary | 25.07 |
| Frequency | 12.64 |
| Recency | 0.89 |

Monetary and Frequency showed strong positive skewness, while Recency had comparatively lower skewness.

After separating potential wholesale customers, the skewness values for regular customers became:

| Variable | All Customers | Regular Customers |
|---|---:|---:|
| Monetary | 25.07 | 1.46 |
| Frequency | 12.64 | 4.57 |
| Recency | 0.89 | 0.76 |

Although the separation substantially reduced skewness, Monetary and Frequency still showed right-skewed distributions.

### 5.2 Log Transformation

Log transformation using `np.log1p()` was applied to Monetary and Frequency.

Recency was also tested with log transformation, but the resulting distribution became negatively skewed. Therefore, Recency was kept in its original form.

**Skewness after transformation:**

| Variable | Before | After | Decision |
|---|---:|---:|---|
| Monetary | 1.46 | -0.36 | Apply log transformation |
| Frequency | 4.57 | 0.63 | Apply log transformation |
| Recency | 0.76 | -0.71 | Keep original values |

Log transformation substantially reduced the skewness of Monetary and Frequency. However, applying it to Recency reversed the direction of its skewness instead of improving the distribution.

![Distributions After Log Transformation](images/log-transformation.png)

### 5.3 Feature Scaling

After log transformation, the RFM features still had different numerical ranges:

| Feature | Approximate Range |
|---|---:|
| Recency | 0–738 |
| Log Monetary | 1.4–8.5 |
| Log Frequency | 0.7–4.6 |

Since K-Means uses Euclidean distance, Recency could dominate the distance calculations if the features were not scaled.

To prevent this, `StandardScaler` was applied to all three features:

- Monetary (log-transformed)
- Recency (original)
- Frequency (log-transformed)

**Scaling Results:**

| Metric | Result |
|---|---|
| Number of customers | 5,245 |
| Number of features | 3 |
| Feature means | Approximately 0 |
| Feature standard deviations | 1 |
| Scaled data shape | `(5245, 3)` |

The resulting scaled dataset is stored in `scaled_data`.

The preprocessing stage is now complete, and the data is ready for K-Means clustering.

---

## 6. K-Means Customer Segmentation *(In Progress)*

K-Means will be applied to the scaled RFM features of regular customers.

The algorithm iteratively assigns customers to the nearest centroid and updates cluster centers until convergence.

### Selecting the Optimal Number of Clusters

Two evaluation methods will be used to determine the appropriate number of clusters:

- **Elbow Method:** Examines how within-cluster sum of squares changes as the number of clusters increases.
- **Silhouette Score:** Evaluates how well-separated and cohesive the resulting clusters are.

### Next Steps

- [ ] Determine the optimal number of clusters using Elbow Method.
- [ ] Evaluate cluster quality using Silhouette Score.
- [ ] Fit the K-Means model.
- [ ] Profile and interpret the resulting customer segments.
- [ ] Identify high-value, loyal, and inactive customer groups.
- [ ] Evaluate the potential wholesale segment separately.
- [ ] Optionally compare the results with a model using all customers.


---

## 7. XGBoost Churn Prediction *(Planned)*

The next major stage will focus on developing a supervised learning model to predict customer churn.

The planned approach includes:

- Creating customer features from historical transactions.
- Defining a time-based cutoff date.
- Using the following 90-day period to determine churn.
- Applying a time-based train/test split.
- Training an XGBoost classifier.
- Evaluating model performance using appropriate classification metrics.
- Analyzing feature importance.

The target definition and feature selection will be designed to prevent data leakage.

---

## Key Takeaways So Far

- Data cleaning reduced the dataset from 1,067,371 to 779,425 transactions.
- The IQR method identified 633 unusually high-spending customers.
- Separating potential wholesale customers reduced Monetary skewness from 25.07 to 1.46.
- Log transformation improved Monetary and Frequency distributions, but was not suitable for Recency.
- StandardScaler brought the three RFM features to a comparable scale for distance-based clustering.
- The regular customer dataset is now ready for K-Means segmentation.

---

## Repository Structure

```text
online-retail-customer-analysis/
│
├── data/
│   └── online_retail_II.csv
│
├── images/
│   ├── monthly-sales.png
│   ├── top-products.png
│   ├── top-countries.png
│   ├── customer-spending.png
│   ├── customer-spending-boxplot.png
│   ├── rfm-distributions.png
│   ├── regular-customer-distributions.png
│   └── log-transformation.png
│
├── notebook.ipynb
├── README.md
└── .gitignore
```

## How to Run

```bash
git clone https://github.com/sudenazimal/online-retail-customer-analysis.git

cd online-retail-customer-analysis

pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

Download the [Online Retail II dataset from UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place the CSV file in the `data/` directory before running the notebook.
