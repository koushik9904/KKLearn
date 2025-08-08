import numpy as np
import pandas as pd

class pca():
    def __init__(self, n_components=None) -> None:
        self.n_components = n_components
        self.mean = None
        self.principle_components = None

    def fit(self, X):
        n_values = X.shape[0]
        # mean = np.sum(X, axis = 0)/n_values
        mean = np.mean(X, axis=0)
        self.mean = mean
        X_new = X - mean
        print(X_new.shape)

        covariance_matrix = np.dot(X_new.T, X_new)/n_values
        # covariance_matrix = np.cov(X_new, rowvar=False)

        eigen_values, eigen_vectors = np.linalg.eigh(covariance_matrix)

        sorted_indices = np.argsort(eigen_values)[::-1]

        sorted_eigenvalues = eigen_values[sorted_indices]
        sorted_eigenvectors = eigen_vectors[:, sorted_indices]
        required_eigenvectors = eigen_vectors[:, sorted_indices][:, :self.n_components]
        if self.n_components is None:
            return sorted_eigenvalues, sorted_eigenvectors
        else:
            self.principle_components = required_eigenvectors
            return required_eigenvectors

    def transform(self, principle_components, X):
        X_new = X - np.mean(X, axis=0)
        X_transformed = np.dot(X_new, principle_components)

        return X_transformed

    def inverse_transform(self, X_transformed):
        # Reconstruct the original data by reversing the PCA transformation
        X_reconstructed = np.dot(X_transformed, self.principal_components.T) + self.mean
        return X_reconstructed

    def checkPCA(self, X_transformed, X_original, tolerance=1e-6):
        # Inverse transform the reduced data to reconstruct the original dataset
        X_reconstructed = self.inverse_transform(X_transformed)

        # Check if the reconstructed data is close to the original data
        reconstruction_error = np.linalg.norm(X_original - X_reconstructed) / np.linalg.norm(X_original)

        print(f"Reconstruction error: {reconstruction_error}")
        
        if reconstruction_error < tolerance:
            print("PCA reconstruction is successful within the given tolerance.")
            return True
        else:
            print("PCA reconstruction failed within the given tolerance.")
            return False
    # def checkPCA(self, X_transformed):
    #     print(X_transformed.shape[1])
    #     if X_transformed.shape[0] == self.n_components:
    #         return True
    #     else:
    #         return False


if __name__ == "__main__":
    df = pd.read_feather('../../data/external/word-embeddings.feather')
    X = np.stack(df['vit'].values)

    model = pca(n_componenets=2)
    PC = model.fit(X)
    X_transformed = model.transform(PC, X)
    print(model.checkPCA(X_transformed))

