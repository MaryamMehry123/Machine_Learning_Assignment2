import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
df = pd.read_csv('/kaggle/input/datasets/sarthakkasaudhan/countries-dataset/Country-data.csv')

df.head()

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df
df.head()
df.shape
df.info()
df.isnull().sum()
features = [
    'child_mort',
    'exports',
    'health',
    'imports',
    'income',
    'inflation',
    'life_expec',
    'total_fer',
    'gdpp'
]

X = df[features]

X.head()
plt.figure(figsize=(15, 10))

for i, column in enumerate(features, 1):
    plt.subplot(3, 3, i)
    plt.hist(X[column], bins=20)
    plt.title(column)
    plt.xlabel(column)
    plt.ylabel('Frequency')

plt.tight_layout()
plt.show()
X.describe()
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled[:5]
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

X_scaled_df.head()
wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

wcss
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title('Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')

plt.xticks(range(1, 11))
plt.grid(True)

plt.show()

silhouette_scores = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    score = silhouette_score(X_scaled, cluster_labels)
    silhouette_scores.append(score)

silhouette_scores
silhouette_scores = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    score = silhouette_score(X_scaled, cluster_labels)
    silhouette_scores.append(score)

silhouette_scores
silhouette_results = pd.DataFrame({
    'K': range(2, 11),
    'Silhouette Score': silhouette_scores
})

silhouette_results
plt.figure(figsize=(8, 5))

plt.plot(
    silhouette_results['K'],
    silhouette_results['Silhouette Score'],
    marker='o'
)

plt.title('Silhouette Score')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')

plt.xticks(range(2, 11))
plt.grid(True)

plt.show()
best_k = silhouette_results.loc[
    silhouette_results['Silhouette Score'].idxmax(),
    'K'
]

best_score = silhouette_results['Silhouette Score'].max()

print("Best K:", best_k)
print("Best Silhouette Score:", best_score)
print("Best K:", best_k)
print("Best Silhouette Score:", best_score)
final_k = 5
kmeans = KMeans(
    n_clusters=final_k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters

df.head()
df['Cluster'].value_counts().sort_index()
cluster_summary = df.groupby('Cluster')[features].mean()

cluster_summary
cluster_summary.sort_values('income')
for cluster in sorted(df['Cluster'].unique()):
    print(f"\nCluster {cluster}")
    print(df[df['Cluster'] == cluster]['country'].tolist())
plt.figure(figsize=(8, 6))

for cluster in sorted(df['Cluster'].unique()):
    cluster_data = df[df['Cluster'] == cluster]
    
    plt.scatter(
        cluster_data['income'],
        #cluster_data['life_expec'],
        #cluster_data['child_mort'],
        cluster_data['gdpp'],
        label=f'Cluster {cluster}'
    )

plt.title('Country Clusters: Income vs GDPP')
plt.xlabel('Income')
#plt.xlabel('Life Expectancy')
#plt.ylabel('Child Mortality')
plt.ylabel('GDP per capita')
plt.legend()
plt.grid(True)

plt.show()
df['Cluster'].value_counts().sort_index()
cluster_summary
df['Cluster'].value_counts().sort_index()
print("Cluster 2:")
print(df[df['Cluster'] == 2]['country'].tolist())

print("\nCluster 4:")
print(df[df['Cluster'] == 4]['country'].tolist())
plt.figure(figsize=(8, 6))

for cluster in sorted(df['Cluster'].unique()):
    cluster_data = df[df['Cluster'] == cluster]

    plt.scatter(
        cluster_data['income'],
        cluster_data['gdpp'],
        label=f'Cluster {cluster}'
    )

plt.title('Country Development Clusters')
plt.xlabel('Income')
plt.ylabel('GDP per capita')
plt.legend()
plt.grid(True)

plt.show()
cluster_summary = df.groupby('Cluster')[features].mean().round(2)

cluster_summary
