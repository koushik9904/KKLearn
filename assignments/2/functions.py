import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as hc
from scipy.spatial.distance import pdist
import numpy as np
import pandas as pd
import time
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.k_means.k_means import kMeans

# elbow method
def elbow_method(X_train, max_k=20):
    wcss = []
    for k in range(1, max_k+1):
        kmeans = kMeans(k=k)
        kmeans.fit(X_train)
        wcss.append(kmeans.getCost(X_train))
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_k+1), wcss, marker='o')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
    
    # max_wcss = max(wcss)
    # plt.yticks(np.arange(2000, max_wcss + 200, 200))
    plt.show()

    return wcss


# Plot 2D data
def plot_2D(X_transformed):
    plt.figure(figsize=(8, 6))
    plt.scatter(X_transformed[:, 0], X_transformed[:, 1], c='blue', marker='o', edgecolor='k')
    plt.title("2D PCA Transformed Data")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True)
    plt.show()


def plot_3D(X_transformed):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Scatter plot in 3D
    ax.scatter(X_transformed[:, 0], X_transformed[:, 1], X_transformed[:, 2], c='blue', marker='o', edgecolor='k')
    
    ax.set_title("3D PCA Transformed Data")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_zlabel("Principal Component 3")
    
    plt.show()

# def scree_plot(eigen_values):
#     plt.figure(figsize=(8,6))
#     plt.plot(np.arange(1, len(eigen_values)+1), eigen_values, marker='o', linestyle='--')
#     plt.title('Scree Plot')
#     plt.xlabel('Number of Components')
#     plt.ylabel('Eigenvalues (Explained Variance)')
#     plt.grid(True)
#     plt.show()

def scree_plot(eigen_values):
    # Calculate cumulative explained variance
    cumulative_variance = np.cumsum(eigen_values) / np.sum(eigen_values)

    # Create a figure with 2 subplots
    fig, ax = plt.subplots(2, 1, figsize=(8, 10))

    # Plot the scree plot (Explained Variance)
    ax[0].plot(np.arange(1, len(eigen_values)+1), eigen_values, marker='o', linestyle='--')
    ax[0].set_title('Scree Plot (Explained Variance)')
    ax[0].set_xlabel('Number of Components')
    ax[0].set_ylabel('Eigenvalues (Explained Variance)')
    ax[0].grid(True)

    # Plot the cumulative explained variance
    ax[1].plot(np.arange(1, len(cumulative_variance)+1), cumulative_variance, marker='s', linestyle='-', color='orange')
    ax[1].set_title('Cumulative Explained Variance')
    ax[1].set_xlabel('Number of Components')
    ax[1].set_ylabel('Cumulative Explained Variance')
    ax[1].grid(True)

    # Adjust layout and show the plots
    plt.tight_layout()
    plt.show()



def aic_bic_values(aic_values, bic_values, cluster_range):
    # Plot AIC and BIC values
    plt.figure(figsize=(8, 6))
    plt.plot(cluster_range, aic_values, label='AIC', marker='o')
    plt.plot(cluster_range, bic_values, label='BIC', marker='o')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Criterion Value')
    plt.title('AIC and BIC vs Number of Clusters')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_dendrogram(linkage_matrix):
    plt.figure(figsize=(10, 7))
    hc.dendrogram(linkage_matrix)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample index')
    plt.ylabel('Distance')
    plt.show()

def get_distinct_genres():
    df = pd.read_csv("../../data/external/spotify.csv")
    genres = df['track_genre'].unique().tolist()
    return genres

def split_data_by_genre(reduced_data, genre_column='track_genre', split_ratio=(0.8, 0.1, 0.1)):
    genres = reduced_data[genre_column].unique()
    
    X_train, X_val, X_test = [], [], []
    y_train, y_val, y_test = [], [], []
    
    for genre in genres:
        genre_data = reduced_data[reduced_data[genre_column] == genre]
        genre_data = genre_data.sample(frac=1).reset_index(drop=True)  # Shuffle the data
        
        n_total = len(genre_data)
        n_train = int(split_ratio[0] * n_total)
        n_val = int(split_ratio[1] * n_total)
        
        # Split data
        train_data = genre_data.iloc[:n_train]
        val_data = genre_data.iloc[n_train:n_train + n_val]
        test_data = genre_data.iloc[n_train + n_val:]
        
        # Append to respective lists
        X_train.extend(train_data.drop(columns=[genre_column]).values.tolist())
        y_train.extend([genre] * len(train_data))
        
        X_val.extend(val_data.drop(columns=[genre_column]).values.tolist())
        y_val.extend([genre] * len(val_data))
        
        X_test.extend(test_data.drop(columns=[genre_column]).values.tolist())
        y_test.extend([genre] * len(test_data))
    
    return np.array(X_train), np.array(X_val), np.array(X_test), np.array(y_train), np.array(y_val), np.array(y_test)

def measure_inference_time(knn_model, X_test):
    start_time = time.time()
    knn_model.predict(X_test)
    end_time = time.time()
    return end_time - start_time