🌍 Country Development Clustering using K-Means
📌 Overview
This project applies K-Means Clustering to group 167 countries based on nine socioeconomic, health, demographic, and trade indicators from the Country Data dataset. The goal is to identify distinct development profiles, determine the optimal number of clusters using the Elbow Method and Silhouette Score, and interpret what each cluster represents.

Author: Maryam Mehry
Course: Machine Learning & Predictive Analysis — Asian University for Women
Instructor: Professor Kaushik Deb

📊 Dataset & Features
Property	Value
Dataset	Country Data (167 countries)
Clustering Features	child_mort, exports, health, imports, income, inflation, life_expec, total_fer, gdpp
Excluded Column	country (text identifier, not a numerical feature)
Missing Values	None (df.isnull().sum() = 0)
Why country is excluded: K-Means relies on Euclidean distance between numerical features. Country names have no meaningful numerical distance. However, country is retained as an identifier to interpret which countries belong to each cluster.

⚙️ Preprocessing: Feature Scaling
StandardScaler was applied before clustering because the nine features span vastly different numerical ranges (e.g., income/gdpp in the thousands vs. total_fer around 1–7). Without scaling, high-magnitude features would dominate distance calculations and distort cluster assignments.

python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
🔑 Key Findings
1. Choosing K (Elbow + Silhouette)
Elbow Method: WCSS drops sharply up to K = 4–5, then flattens — suggesting a useful range of K = 4–5.

Silhouette Score: Peaks at K = 5 with a score of 0.2993.

Selected: K = 5 — though the modest silhouette score indicates clusters are not perfectly separated.

2. Cluster Summary
Cluster	Countries	Profile	Key Characteristics
0	84	Moderate-development	Income: 12,801 · GDPP: 6,582 · Child mort: 21.6 · Life exp: 73.0
1	47	Lower-development	Income: 3,871 · GDPP: 1,900 · Child mort: 90.8 · Fertility: 4.97
2	3	Very high-income	Income: 64,033 · GDPP: 57,567 · Life exp: 81.4 · Fertility: 1.38 (Luxembourg, Malta, Singapore)
3	32	High-income developed	Income: 44,022 · GDPP: 42,119 · Child mort: 5.2 · Life exp: 80.1
4	1	High-risk outlier	Child mort: 130 · Inflation: 104 · GDPP: 2,330 (Nigeria only)
3. Highest Development Group
Cluster 2 (Luxembourg, Malta, Singapore) has the highest development level across multiple indicators: highest income, highest GDP per capita, highest life expectancy, and lowest fertility.

4. Handling Overlapping Clusters
If clusters overlap heavily in visualization:

Check K using Elbow and Silhouette — don't change K without evidence.

Examine more feature pairs — K-Means uses 9 features, but scatter plots show only 2.

Check for outliers (e.g., Nigeria isolated in Cluster 4).

Review feature usefulness — remove redundant or weakly informative variables.

Reconsider the algorithm — if overlap persists, K-Means may not be ideal; compare with other clustering methods.

🛠️ Tech Stack
Python 3

Pandas / NumPy — data manipulation

Scikit-learn — StandardScaler, KMeans, silhouette_score

Matplotlib / Seaborn — histograms, Elbow & Silhouette plots, cluster scatter plots
