import pandas as pd

# Load dataset
df = pd.read_csv("deliveries.csv")

# =========================
# STEP 1: Total Runs
# =========================
runs = df.groupby('batter')['batsman_runs'].sum().reset_index()
runs.columns = ['Player', 'Runs']

# =========================
# STEP 2: Balls Faced
# =========================
balls = df.groupby('batter')['ball'].count().reset_index()
balls.columns = ['Player', 'Balls']

# =========================
# STEP 3: Merge Runs + Balls
# =========================
stats = pd.merge(runs, balls, on='Player')

# =========================
# STEP 4: Strike Rate
# =========================
stats['SR'] = (stats['Runs'] / stats['Balls']) * 100

# =========================
# STEP 5: Fours
# =========================
fours = df[df['batsman_runs'] == 4].groupby('batter').size().reset_index(name='Fours')

# =========================
# STEP 6: Sixes
# =========================
sixes = df[df['batsman_runs'] == 6].groupby('batter').size().reset_index(name='Six')

# =========================
# STEP 7: Merge all
# =========================
stats = stats.merge(fours, left_on='Player', right_on='batter', how='left')
stats = stats.merge(sixes, left_on='Player', right_on='batter', how='left')

stats.drop(['batter_x', 'batter_y'], axis=1, inplace=True)

# Fill missing values
stats.fillna(0, inplace=True)

# =========================
# OUTPUT
# =========================
print(stats.head())
# =========================
# STEP 8: MATCH-WISE RUNS
# =========================
match_runs = df.groupby(['batter', 'match_id'])['batsman_runs'].sum().reset_index()

# =========================
# STEP 9: AVERAGE (Ave)
# =========================
avg = match_runs.groupby('batter')['batsman_runs'].mean().reset_index()
avg.columns = ['Player', 'Ave']

# =========================
# STEP 10: HALF CENTURIES (50+)
# =========================
hf = match_runs[match_runs['batsman_runs'] >= 50].groupby('batter').size().reset_index(name='HF')
hf.columns = ['Player', 'HF']

# =========================
# STEP 11: MERGE WITH STATS
# =========================
stats = stats.merge(avg, on='Player', how='left')
stats = stats.merge(hf, on='Player', how='left')

stats.fillna(0, inplace=True)

# =========================
# FINAL OUTPUT
# =========================
print(stats.head())
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =========================
# STEP 12: SELECT FEATURES
# =========================
features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF']

X = stats[features]

# =========================
# STEP 13: NORMALIZATION
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# STEP 14: ELBOW METHOD
# =========================
import matplotlib.pyplot as plt

wcss = []

for i in range(1, 8):
    kmeans_test = KMeans(n_clusters=i, random_state=42)
    kmeans_test.fit(X_scaled)
    wcss.append(kmeans_test.inertia_)

plt.plot(range(1, 8), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.show()

# =========================
# STEP 15: FINAL CLUSTERING
# =========================
kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

print(stats.head())
# =========================
# STEP 16: ADD ADVANCED FEATURES
# =========================
# Boundary Percentage
stats['Boundary%'] = ((stats['Fours']*4 + stats['Six']*6) / stats['Runs']) * 100

# Consistency
stats['Consistency'] = stats['Ave'] / stats['SR']

stats.fillna(0, inplace=True)

# =========================
# STEP 17: FILTER PLAYERS
# =========================
stats = stats[stats['Balls'] > 300]

# =========================
# STEP 18: RE-RUN CLUSTERING WITH NEW FEATURES
# =========================
features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF', 'Boundary%', 'Consistency']

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(stats[features])

from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

# =========================
# STEP 19: PCA VISUALIZATION
# =========================
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

import matplotlib.pyplot as plt

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=stats['Cluster'])
plt.title("Player Clusters (PCA)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# =========================
# STEP 20: CLUSTER SUMMARY
# =========================
print("\nCluster Summary:")
print(stats.groupby('Cluster')[['Runs','SR','Ave']].mean())

# =========================
# STEP 21: LABEL CLUSTERS
# =========================
cluster_names = {
    0: "Elite",
    1: "Average",
    2: "Low"
}

stats['Category'] = stats['Cluster'].map(cluster_names)

# =========================
# FINAL OUTPUT
# =========================
print("\nTop Players:")
print(stats[['Player','Runs','SR','Ave','Category']].sort_values(by='Runs', ascending=False).head(10))
print("\n✅ FINAL DATA:")
print(stats.head())

print("\n✅ TOTAL PLAYERS:", len(stats))
# =========================
# EXTRA IMPROVEMENT (FINAL STEP)
# =========================

# Add Boundary %
stats['Boundary%'] = ((stats['Fours']*4 + stats['Six']*6) / stats['Runs'].replace(0,1)) * 100

# Add Consistency
stats['Consistency'] = stats['Ave'] / stats['SR']

# Clean data
stats.replace([float('inf'), -float('inf')], 0, inplace=True)
stats.fillna(0, inplace=True)

# Filter players
stats = stats[stats['Balls'] > 300]

# Re-cluster with new features
features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF', 'Boundary%', 'Consistency']

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

scaler = StandardScaler()
X_scaled = scaler.fit_transform(stats[features])

kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

# Final improved output
print("\n IMPROVED CLUSTER RESULT:")
print(stats[['Player','Runs','SR','Ave','Cluster']].head()) 