import numpy as np


class kMeans:
    def __init__(self, k = 3) -> None:
        self.k = k
        self.centroids = []
        self.y = []

    def fit(self, X_train, max_iterations = 200):
        # Make sure the randomly selected centroids are within the datapoints
        np.random.seed(58)
        self.centroids = np.random.uniform(np.min(X_train, axis=0), np.max(X_train, axis=0), size=(self.k, X_train.shape[1]))

        for _ in range(max_iterations):
            y = []

            for x in X_train:
                distances = self.euclidean_distance(x, self.centroids)
                cluster_num = np.argmin(distances)
                y.append(cluster_num)
            
            y = np.array(y)
            self.y = y

            cluster_indices = []

            for i in range(self.k):
                cluster_indices.append(np.argwhere(y == i))
            

            cluster_centres = []

            for i, inidces in enumerate(cluster_indices):
                if(len(inidces) == 0):
                    cluster_centres.append(self.centroids[i])
                else:
                    cluster_centres.append(np.mean(X_train[inidces], axis=0)[0])

            if np.max(self.centroids - np.array(cluster_centres)) < 0.001:
                break
            else:
                self.centroids = np.array(cluster_centres)

        return y
    
    def predict(self, X_test):
        # Assign each data point in X to the nearest centroid
        y_pred = []
        for x in X_test:
            distances = self.euclidean_distance(x, self.centroids)
            cluster_num = np.argmin(distances)
            y_pred.append(cluster_num)
        
        return np.array(y_pred)

    def getCost(self, X_train):
        # Calculate the Within-Cluster Sum of Squares (WCSS)
        if self.y is None:
            raise ValueError("The model must be fit before calculating the cost.")

        cost = 0
        for i in range(self.k):
            cluster_points = X_train[self.y == i]
            if len(cluster_points) > 0:
                cost += np.sum(np.linalg.norm(cluster_points - self.centroids[i])**2)
        
        return cost
        
    @staticmethod
    def euclidean_distance(data_point, centroids):
        return np.sqrt(np.sum((centroids - data_point)**2, axis = 1))

