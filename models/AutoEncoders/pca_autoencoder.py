import numpy as np
import torch
import torch.nn as nn

class PcaAutoencoder(nn.Module):
    def __init__(self, n_components):
        super(PcaAutoencoder, self).__init__()
        self.n_components = n_components
        self.mean = None
        self.eigenvectors = None

    def fit(self, data):
        # Flatten the data and calculate the mean
        # data_flat = data.view(data.size(0), -1).numpy()
        data_flat = data.view(data.shape[0], -1).numpy()  # Flatten to (num_samples, num_features)
        self.mean = np.mean(data_flat, axis=0)

        # Center the data
        data_centered = data_flat - self.mean

        # Calculate covariance matrix and eigenvalues/eigenvectors
        covariance_matrix = np.cov(data_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Sort eigenvectors by largest eigenvalues
        sorted_indices = np.argsort(eigenvalues)[::-1]
        self.eigenvectors = eigenvectors[:, sorted_indices[:self.n_components]]

    def encode(self, data):
        # Flatten and center the data
        data_flat = data.view(data.size(0), -1).numpy()
        data_centered = data_flat - self.mean

        # Project data onto the principal components
        return torch.tensor(np.dot(data_centered, self.eigenvectors), dtype=torch.float32)

    def forward(self, data):
        # Encode and then decode for reconstruction
        encoded = self.encode(data).numpy()

        # Reconstruct the data by reversing the encoding
        reconstructed = np.dot(encoded, self.eigenvectors.T) + self.mean
        return torch.tensor(reconstructed, dtype=torch.float32).view(data.size())
