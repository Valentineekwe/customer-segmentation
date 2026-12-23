# Customer Segmentation — RFM + K-Means Clustering

Segment retail customers by their buying behaviour (Recency, Frequency, Monetary) so marketing can stop treating all customers the same.

Built with Python, scikit-learn, and Streamlit.

## What This Project Does
1. Cleans the UCI Online Retail dataset (541,909 transactions, Dec 2010 - Dec 2011)
2. Builds RFM features per customer:
   - Recency: Days since last purchase
   - Frequency: Number of purchases
   - Monetary: Total spend
3. Applies log-transform + StandardScaler
4. Compares K-Means, Hierarchical Clustering, and DBSCAN using Silhouette, Davies-Bouldin, and Calinski-Harabasz scores
5. Selects K-Means with K=5 as the final model
6. Validates clusters on future behaviour (future purchase rate, future revenue)
7. Deploys an interactive Streamlit dashboard to segment new customers

## 🗂️ Project Structure


## 🧩 The 5 Customer Segments

| Cluster | Segment Name | Profile |
| :--- | :--- | :--- |
| 0 | At-Risk / Hibernating | Large group, bought long ago, bought once, low spend |
| 1 | Lost / One-Time | Very high recency, 1 purchase, low spend |
| 2 | Regular / Loyal | Recent, bought ~2-3 times, medium spend |
| 3 | Champions / VIP | Very recent, frequent, highest spend |
| 4 | Big Spenders / Potential VIP** | Recent, few purchases but very high spend per order |

> Cluster numbers may shift slightly on re-run. Check `cluster_profile` table in the notebook for exact means.

## How to Run Locally
# 1. Clone
git clone https://github.com/Valentineekwe/customer-segmentation.git
cd customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
