import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=300, n_features=2, centers=4, cluster_std=0.60, random_state=0)

k = 4 # We know there are 4 true clusters in our synthetic data
kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=0)
cluster_labels = kmeans.fit_predict(X) 

# Calculate Silhouette Score for K=4
sil_score = silhouette_score(X, cluster_labels)
print(f"Silhouette Score for K={k}: {sil_score:.2f}")


# Demonstrating Silhouette Score for a range of K values
silhouette_scores = []
range_n_clusters = list(range(2, 11)) # Typically start from 2 clusters

for num_clusters in range_n_clusters:
    kmeans = KMeans(n_clusters=num_clusters, init='k-means++', max_iter=300, n_init=10, random_state=0)
    cluster_labels = kmeans.fit_predict(X)
    score = silhouette_score(X, cluster_labels)
    silhouette_scores.append(score)

plt.figure(figsize=(10, 6))
plt.plot(range_n_clusters, silhouette_scores, marker='o', linestyle='--')
plt.title('Silhouette Score For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.xticks(range_n_clusters)
plt.grid(True)
plt.show()

optimal_k_silhouette = range_n_clusters[silhouette_scores.index(max(silhouette_scores))]
print(f"Optimal K suggested by Silhouette Score: {optimal_k_silhouette}")