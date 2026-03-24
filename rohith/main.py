import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("data/raw/data.csv", encoding='ISO-8859-1')

# =========================
# 2. Data Preprocessing
# =========================
df = df.dropna(subset=['CustomerID'])
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

# =========================
# 3. Feature Engineering (RFM)
# =========================
reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

columns = df.columns

if 'InvoiceNo' in columns:
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalAmount': 'sum'
    })
elif 'Invoice' in columns:
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'Invoice': 'nunique',
        'TotalAmount': 'sum'
    })
elif 'Invoice ID' in columns:
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'Invoice ID': 'nunique',
        'TotalAmount': 'sum'
    })
else:
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'Quantity': 'sum',
        'TotalAmount': 'sum'
    })

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# =========================
# 4. Scaling
# =========================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(rfm)

# =========================
# 5. Clustering Models
# =========================
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_data)

hierarchical = AgglomerativeClustering(n_clusters=4)
hier_labels = hierarchical.fit_predict(scaled_data)

dbscan = DBSCAN(eps=0.5, min_samples=5)
db_labels = dbscan.fit_predict(scaled_data)

gmm = GaussianMixture(n_components=4, random_state=42)
gmm_labels = gmm.fit_predict(scaled_data)

# =========================
# 6. Evaluation
# =========================
def evaluate(data, labels, name):
    if len(set(labels)) > 1:
        sil = silhouette_score(data, labels)
        db = davies_bouldin_score(data, labels)
        print(f"{name} → Silhouette Score: {sil:.3f}")
        print(f"{name} → Davies-Bouldin Index: {db:.3f}")
        print("-" * 40)
    else:
        print(f"{name} → Invalid clustering")

print("\nModel Evaluation:\n")
evaluate(scaled_data, kmeans_labels, "KMeans")
evaluate(scaled_data, hier_labels, "Hierarchical")
evaluate(scaled_data, db_labels, "DBSCAN")
evaluate(scaled_data, gmm_labels, "GMM")

# =========================
# 7. Save Output
# =========================
rfm['Cluster'] = kmeans_labels
rfm.to_csv("results/customer_segments.csv")

print("\nClustering completed. Results saved to results/customer_segments.csv")