import numpy as np
import tqdm

class knn_best():
    def __init__(self, k, distance_metric = 'manhattan') -> None:
        self.k = k
        self.distance_metric = distance_metric

    def fit(self, X_train, y):
        self.X_train = np.array(X_train) 
        self.y = np.array(y) 
    
    def predict(self, X_test, batch_size=100):
        # Convert X_test to a numpy array
        X_test = np.array(X_test)
        
        predictions = []
        
        # Process in batches
        for i in range(0, len(X_test), batch_size):
            X_batch = X_test[i:i + batch_size]
            
            # Calculate distances for the current batch
            # distances = np.sqrt(np.sum((self.X_train - X_batch[:, np.newaxis]) ** 2, axis=2))
            distances = self._compute_distances(X_batch)

            # Took from chatgpt to partially sort for less execution time
            # Get the indices of the k smallest distances
            first_k = np.argpartition(distances, self.k, axis=1)[:, :self.k]
            # Get the k nearest neighbors for each test point in the batch
            k_nearest = self.y[first_k]

            # Took from chatgpt to find most common class
            # Find the most common class among the k nearest neighbors
            batch_predictions = np.array([np.bincount(nearest).argmax() for nearest in k_nearest])
            
            predictions.extend(batch_predictions)
        
        return predictions
    
    def _compute_distances(self, X_batch):
        if self.distance_metric == 'euclidean':
            distances = np.sqrt(np.sum((self.X_train - X_batch[:, np.newaxis]) ** 2, axis=2))
        elif self.distance_metric == 'manhattan':
            distances = np.sum(np.abs(self.X_train - X_batch[:, np.newaxis]), axis=2)
        elif self.distance_metric == 'cosine':
            # Asked Chatgpt for finding norms in denominator of formula
            X_train_norm = self.X_train / np.linalg.norm(self.X_train, axis=1, keepdims=True)
            X_batch_norm = X_batch / np.linalg.norm(X_batch, axis=1, keepdims=True)
            cosine_similarity = np.dot(X_batch_norm, X_train_norm.T)
            distances = 1 - cosine_similarity
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
        
        return distances




