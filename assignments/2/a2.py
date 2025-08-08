import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as hc
from scipy.spatial.distance import pdist
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.k_means.k_means import kMeans
from models.pca.pca import pca
from models.gmm.gmm import gmm
from models.knn.knn import knn_best
from performance_measures.classification_metrics import ClassificationMetrics
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from functions import elbow_method, plot_2D, plot_3D, scree_plot, aic_bic_values, plot_dendrogram, split_data_by_genre, measure_inference_time

file_path = "../../data/external/word-embeddings.feather"
file_path2 = "../../data/external/data.csv"

df = pd.read_feather(file_path)
X_train = np.array(df['vit'].tolist())



# data = pd.read_csv(file_path2)
# X = data[['x', 'y']].values

# second dataset(task-3)

# kmeans_model = kMeans(k=3)
# labels = kmeans_model.fit(X)
# # labels = data[['color']].values

# # Scatter plot of data points with cluster coloring
# plt.figure(figsize=(8, 6))
# plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50, alpha=0.6)

# # Plot the centroids
# centroids = kmeans_model.centroids
# plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, marker='x', label='Centers')

# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('KMeans Clustering')
# plt.legend()
# plt.show()





# task-3

wcss = elbow_method(X_train, max_k=10)


kkmeans1 = 5

kmeans = kMeans(k=kkmeans1)
kmeans.fit(X_train)
print(kmeans.getCost(X_train))











#task-4


aic_values = []
bic_values = []
cluster_range = range(1, 21)

    # Try different values of k (number of clusters)
for k in cluster_range:
    gmm_model = gmm(k=k)
    # gmm_model = GaussianMixture(n_components=k, random_state=42)
    gmm_model.fit(X_train)
    # aic, bic = gmm_model.aic(X_train), gmm_model.bic(X_train)
    aic, bic = gmm_model.calculate_aic_bic(X_train=X_train)
    aic_values.append(aic)
    bic_values.append(bic)
    print(f'k={k}: AIC={aic}, BIC={bic}')

aic_bic_values(aic_values, bic_values, cluster_range)

kgmm1 = 1 #From above graph







# Task - 5
model = pca(n_components=2)
PC = model.fit(X_train)
X_transformed = model.transform(PC, X_train)

print(X_transformed.shape[0])

if X_transformed.shape[1] == 2:
    plot_2D(X_transformed)
elif X_transformed.shape[1] == 3:
    plot_3D(X_transformed)
k2 = 3










# Task-6

#6.1
kmeans_k2 = kMeans(k=k2)
kmeans_k2.fit(X_train)
print(kmeans_k2.getCost(X_train))


#6.2
pca_model = pca()

eigen_values, eigen_vectors = pca_model.fit(X_train)

scree_plot(eigen_values[:20])

pca_model = pca(n_components=5)
principal_components = pca_model.fit(X_train)

reduced_dataset = pca_model.transform(principal_components, X_train)



print(f"Reduced dataset shape: {reduced_dataset.shape}")

wcss = elbow_method(reduced_dataset, max_k=20)


kkmeans3 = 6

kmeans = kMeans(k=kkmeans3)
kmeans.fit(X_train)
print(kmeans.getCost(X_train))



# #6.3
gmm_model = gmm(k=k2)
gmm_model.fit(reduced_dataset) 
print(gmm_model.getLikelihood(reduced_dataset))



#6.4
aic_values = []
bic_values = []
cluster_range = range(1, 21)

for k in cluster_range:
    gmm_model = gmm(k=k)
    # gmm_model = GaussianMixture(n_components=k, random_state=42)
    gmm_model.fit(reduced_dataset)
    # aic, bic = gmm_model.aic(X_train), gmm_model.bic(X_train)
    aic, bic = gmm_model.calculate_aic_bic(X_train=reduced_dataset)
    aic_values.append(aic)
    bic_values.append(bic)
    print(f'k={k}: AIC={aic}, BIC={bic}')

aic_bic_values(aic_values, bic_values, cluster_range)
#from above graph
kgmm3 = 2

gmm_model = gmm(k=kgmm3)
# gmm_model = GaussianMixture(n_components=k, random_state=42)
gmm_model.fit(reduced_dataset)
# aic, bic = gmm_model.aic(X_train), gmm_model.bic(X_train)
aic, bic = gmm_model.calculate_aic_bic(X_train=reduced_dataset)
print(f'k={kgmm3}: AIC={aic}, BIC={bic}')
print(gmm_model.getLikelihood(reduced_dataset))








#Task - 7
#7.1 K- Means Cluster Analysis
model_kkmeans1 = kMeans(k=kkmeans1)
model_k2 = kMeans(k=k2)
model_kkmeans3 = kMeans(k=kkmeans3)

labels_kkmeans1 = model_kkmeans1.fit(X_train)
labels_k2 = model_k2.fit(X_train)
labels_kkmeans3 = model_kkmeans3.fit(X_train)

silhouette_kkmeans1 = silhouette_score(X_train, labels_kkmeans1)
silhouette_k2 = silhouette_score(X_train, labels_k2)
silhouette_kkmeans3 = silhouette_score(X_train, labels_kkmeans3)

print(f"Silhouette Score for kkmeans1: {silhouette_kkmeans1}")
print(f"Silhouette Score for k2: {silhouette_k2}")
print(f"Silhouette Score for kkmeans3: {silhouette_kkmeans3}")

best_model = np.argmax([silhouette_kkmeans1, silhouette_k2, silhouette_kkmeans3])
kkmeans = None
if best_model == 0:
    print("kkmeans1 produces the most coherent clusters.")
    best_k = "kkmeans1"
    kkmeans = kkmeans1
elif best_model == 1:
    print("k2 produces the most coherent clusters.")
    best_k = "k2"
    kkmeans = k2
else:
    print("kkmeans3 produces the most coherent clusters.")
    best_k = "kkmeans3"
    kkmeans = kkmeans3



#7.2  GMM Cluster Analysis
model_kgmm1 = gmm(k=kgmm1)
model_k2 = gmm(k=k2)
model_kgmm3 = gmm(k=kgmm3)

model_kgmm1.fit(X_train)
liklihood_kgmm1 = model_kgmm1.getLikelihood(X_train)
model_k2.fit(X_train)
liklihood_k2 = model_k2.getLikelihood(X_train)
model_kgmm3.fit(X_train)
liklihood_kgmm3 = model_kgmm3.getLikelihood(X_train)

print(f"Liklihood for kgmm1: {liklihood_kgmm1}")
print(f"Liklihood Score for k2: {liklihood_k2}")
print(f"Liklihood Score for kgmm3: {liklihood_kgmm3}")

best_model = np.argmax([liklihood_kgmm1, liklihood_k2, liklihood_kgmm3])
kgmm = None
if best_model == 0:
    print("kgmm1 produces the most coherent clusters.")
    best_k = "kgmm1"
    kgmm = kgmm1
elif best_model == 1:
    print("k2 produces the most coherent clusters.")
    best_k = "k2"
    kgmm = k2
else:
    print("kgmm3 produces the most coherent clusters.")
    best_k = "kgmm3"
    kgmm = kgmm3


 
# 7.3 Compare K-Means and GMMs
kmeans_best = kMeans(k=kkmeans)
kgmm_best = gmm(k=kgmm)

kmeans_best.fit(X_train)
kgmm_best.fit(X_train)

labels_kmeans = kmeans_best.predict(X_train)
labels_gmm = kgmm_best.predict()

silhouette_kkmeans = silhouette_score(X_train, labels_kmeans)
silhouette_kgmm = silhouette_score(X_train, labels_gmm)

print(f"Silhouette Score for kkmeans: {silhouette_kkmeans}")
print(f"Silhouette Score for kgmm: {silhouette_kgmm}")








# Task - 8
# 8.1
linkage_matrix = hc.linkage(X_train, method='ward') 

plot_dendrogram(linkage_matrix)



#8.2
linkage_methods = ['single', 'complete', 'average', 'ward']
distance_metrics = ['euclidean', 'cityblock', 'cosine', 'chebyshev']

for method in linkage_methods:
    for metric in distance_metrics:
        if method == 'ward' and metric != 'euclidean':
            continue
        plt.figure(figsize=(10, 7))
        pairwise_distances = pdist(X_train, metric=metric)
        Z = hc.linkage(pairwise_distances, method=method)
        hc.dendrogram(Z)
        plt.title(f'Dendrogram with {method} linkage and {metric} distance')
        plt.xlabel('Sample index')
        plt.ylabel('Distance')
        plt.show()



#8.3
Z = hc.linkage(X_train, method='ward', metric='euclidean')

kbest1 = 3  
kbest2 = 3  

clusters_kbest1 = hc.fcluster(Z, t=kbest1, criterion='maxclust')
clusters_kbest2 = hc.fcluster(Z, t=kbest2, criterion='maxclust')

# Step 3: Perform K-Means and GMM clustering for comparison
kmeans = kMeans(k=kbest1)
kmeans.fit(X_train)
kmeans_labels = kmeans.predict(X_train)


Gmm = gmm(k=kbest2)
Gmm.fit(X_train)
gmm_labels = Gmm.predict()

# Step 4: Compute the Silhouette Scores for each clustering solution
silhouette_hc_kbest1 = silhouette_score(X_train, clusters_kbest1)
silhouette_hc_kbest2 = silhouette_score(X_train, clusters_kbest2)
silhouette_kmeans = silhouette_score(X_train, kmeans_labels)
silhouette_gmm = silhouette_score(X_train, gmm_labels)

# Step 5: Print and Compare the Silhouette Scores
print(f'Silhouette score for Hierarchical Clustering (kbest1={kbest1}): {silhouette_hc_kbest1}')
print(f'Silhouette score for Hierarchical Clustering (kbest2={kbest2}): {silhouette_hc_kbest2}')
print(f'Silhouette score for K-Means (kbest1={kbest1}): {silhouette_kmeans}')
print(f'Silhouette score for GMM (kbest2={kbest2}): {silhouette_gmm}')









#Task - 9
df = pd.read_csv('../../data/interim/spotify_normalised.csv')


numerical_columns = ['popularity', 'duration_ms', 'danceability', 'energy', 'key', 'loudness', 
                     'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 
                     'valence', 'tempo', 'time_signature']
numerical_data = df[numerical_columns]

model_pca = pca()
eigenvalues, eigenvectors = model_pca.fit(numerical_data)

scree_plot(eigenvalues)

optimal_dimensions = 7

pca_model = pca(n_components=optimal_dimensions)
principle_componenets = pca_model.fit(numerical_data)
reduced_data = pca_model.transform(principle_componenets, numerical_data)


genres = df['track_genre'].unique()
genre_dict = {genre: idx for idx, genre in enumerate(genres)}


reduced_spotify = pd.DataFrame(reduced_data, columns=[f'PC{i+1}' for i in range(optimal_dimensions)])
reduced_spotify['track_genre'] = df['track_genre'].map(genre_dict)

reduced_spotify.to_csv("../../data/interim/reduced_spotify.csv", index=False)


X_train, X_val, X_test, y_train, y_val, y_test = split_data_by_genre(reduced_spotify)


knn_model = knn_best(k=16)

knn_model.fit(X_train, y_train)

y_pred = knn_model.predict(X_val)
metrics = ClassificationMetrics()
values = metrics.calculate_metrics(y_val, y_pred)

print(values)

reduced_inference_time = measure_inference_time(knn_model, X_val)

numerical_data['track_genre'] = df['track_genre'].map(genre_dict)

X_train, X_val, X_test, y_train, y_val, y_test = split_data_by_genre(numerical_data)

actual_knn = knn_best(16)
actual_knn.fit(X_train, y_train)

actual_inference_time = measure_inference_time(actual_knn, X_val)

print(f"Inference time (Complete Dataset): {actual_inference_time:.4f} seconds")
print(f"Inference time (Reduced Dataset): {reduced_inference_time:.4f} seconds")


inference_times = [actual_inference_time, reduced_inference_time]
labels = ['Complete Dataset', 'Reduced Dataset']

plt.figure(figsize=(8, 6))
plt.bar(labels, inference_times, color=['blue', 'green'])
plt.ylabel('Inference Time (seconds)')
plt.title('KNN Inference Time: Complete vs Reduced Dataset')
plt.show()
