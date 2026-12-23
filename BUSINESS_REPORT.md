# Business Report: Customer Segmentation for a UK Online Retailer

**Project:** Customer Segmentation using RFM + K-Means Clustering
**Dataset:** UCI Online Retail (01 Dec 2010 - 09 Dec 2011)
**Tools:** Python, Pandas, Scikit-learn, Streamlit

---

## 1. Executive Summary

The retailer was treating all 4,372 customers the same — sending the same offers to a VIP who buys every week and a customer who bought once a year ago and never returned.

This project segments customers by actual behaviour using RFM (Recency, Frequency, Monetary) and K-Means clustering.

**Result:** 5 distinct, actionable segments were found. The business can now focus retention spend on customers most likely to buy again, win back high-value customers before they churn, and stop wasting discounts on customers who will never return.

## 2. Business Problem

1. No clear view of who the valuable customers are
2. Marketing spend is spread evenly, so ROI is low
3. High-value customers are churning silently
4. No system to score / segment a new customer automatically

## 3. Data

- **Source:** UCI Online Retail dataset
- **Rows:** 541,909 transactions before cleaning
- **Columns:** InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
- **Period:** Dec 2010 - Dec 2011

### Cleaning Done
- Removed rows with missing CustomerID (24.9% missing)
- Removed 5,225 duplicate rows
- Removed cancelled orders (InvoiceNo starting with 'C')
- Removed returns / negative Quantity and zero/negative UnitPrice
- Created `Revenue = Quantity * UnitPrice`

### Key Business Findings (EDA)
- **Total Revenue:** £8,878,408.30
- **UK dominates:** ~90%+ of transactions and revenue. Germany, France, Spain are next but far behind.
- **Revenue is highly concentrated:** Top 10 customers generate a disproportionate share of revenue.
- **Monthly revenue is seasonal:** Peaks in Nov-Dec (Christmas / gifting period).
- Quantity and Revenue are strongly correlated; UnitPrice alone is not a predictor of total spend.

## 4. Methodology

### Step 1: RFM Features
A cutoff date of **30 Sep 2011** was used to split data into:
- **Historical period:** To build RFM and train the model
- **Future / Validation period:** Oct - Dec 2011, to check if segments actually predict future buying

For each customer in the historical period:
- **Recency =** Reference Date - Last Purchase Date (in days)
- **Frequency =** Number of unique invoices
- **Monetary =** Sum(Revenue)

### Step 2: Preprocessing
- `log1p` transform on Frequency and Monetary (highly skewed)
- StandardScaler on all 3 RFM features

### Step 3: Model Comparison
Three clustering models were compared on K = 2 to 10 using:
- Silhouette Score (higher = better)
- Davies-Bouldin Index (lower = better)
- Calinski-Harabasz Index (higher = better)

| Model | Best K | Verdict |
| :--- | :--- | :--- |
| **K-Means** | **5** | **Chosen - Best balance of separation + business interpretability** |
| Hierarchical (Ward) | 5 | Good, but slower and harder to deploy for new customers |
| DBSCAN | - | Poor - most customers labelled as noise / one giant cluster |

Elbow Method also supported K=5.

### Step 4: Validation
Clusters were validated on the future period. Segments that looked good historically also behaved differently in the future — e.g. Champions had the highest future active rate and future revenue, At-Risk had the lowest.

## 5. The 5 Segments — What They Mean

### Cluster 3: Champions / VIPs (Smallest, Most Valuable)
- Bought very recently (Avg Recency ~8 days)
- Buy often, spend the most
- **Action:** VIP program, early access, personal thank-you, exclusive drops. Do NOT discount heavily — they already buy.

### Cluster 2: Loyal / Regulars
- Recent, buy 2-3 times, medium-high spend
- **Action:** Loyalty points, bundle offers, "buy again" reminders. Goal is to push them to Champions.

### Cluster 4: Big Spenders / Potential VIPs
- Recent, few purchases but very high spend per order
- **Action:** High-touch service, premium packaging, invite to VIP. One more purchase can move them to Champions.

### Cluster 0: At-Risk / Hibernating (Largest Group)
- Last purchase ~5 months ago, bought once, low spend
- **Action:** Win-back campaign within 30 days — "We miss you" + small incentive. If no response, move to Lost.

### Cluster 1: Lost / One-Time Buyers
- Last purchase ~8-9 months ago, 1 purchase only
- **Action:** Do NOT spend much here. One low-cost reactivation email. If no response, suppress from paid campaigns.

## 6. Business Recommendations

**1. Stop blanket discounts.**
Give discounts only to At-Risk high-monetary customers. Champions don't need them.

**2. Protect Champions first.**
They are <10% of customers but drive a large share of revenue. A 5% churn in this group hurts more than losing 100 one-time buyers.

**3. Automate segmentation.**
Use the deployed Streamlit app: upload new RFM data → get Cluster + Segment instantly for any customer.

**4. Focus international growth second.**
UK is the core. Before expanding, fix retention in the UK where the data is strongest.

**5. Time campaigns to seasonality.**
Plan stock and campaigns for Sep-Dec peak. Start win-back in August before the peak, not after.

## 7. Limitations & Next Steps
- Dataset is from 2010-2011 and UK-centric — behaviour may have changed.
- RFM only uses transaction data. No product, website, or demographic data.
- **Next steps:** Add product-category preferences, add CLV prediction, test win-back campaign with A/B test, retrain model quarterly.

## 8. Deliverables
- `notebooks/customer_segmentation.ipynb` — Full analysis
- `app.py` — Streamlit segmentation dashboard
- `models/rfm_scaler.pkl`, `models/kmeans_model.pkl` — Trained artifacts
- `outputs/customer_segments.csv` — Segmented customer list

## 9. How to Use This Report
For a non-technical manager: Read Sections 1, 5, and 6 only.
For a technical reviewer: Read Sections 3, 4, and the notebook.
