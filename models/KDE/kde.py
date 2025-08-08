import numpy as np
import matplotlib.pyplot as plt

class KDE:
    def __init__(self, kernel='gaussian', bandwidth=1.0):
        self.kernel = kernel
        self.bandwidth = bandwidth
        self.data = None

    def fit(self, data):
        self.data = data

    def kernel_function(self, u):
        if self.kernel == 'gaussian':
            return (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * u ** 2)
        elif self.kernel == 'box':
            return 0.5 * np.where(np.abs(u) <= 1, 1, 0)
        elif self.kernel == 'triangular':
            return np.maximum(1 - np.abs(u), 0)
        else:
            raise ValueError("Kernel type not recognized. Use 'gaussian', 'box', or 'triangular'.")

    def predict(self, x):
        densities = []
        for xi in x:
            # Compute the distance from each data point and scale by bandwidth
            u = (self.data - xi) / self.bandwidth
            # Apply kernel function and sum over all data points
            kernel_vals = self.kernel_function(np.linalg.norm(u, axis=1))
            density = np.sum(kernel_vals) / (len(self.data) * self.bandwidth ** self.data.shape[1])
            densities.append(density)
        return np.array(densities)

    def visualize(self, resolution=100):
        
        x_min, y_min = self.data.min(axis=0) - 1
        x_max, y_max = self.data.max(axis=0) + 1
        x_grid = np.linspace(x_min, x_max, resolution)
        y_grid = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Compute the density over the grid
        xy_grid = np.vstack([X.ravel(), Y.ravel()]).T
        density = self.predict(xy_grid).reshape(resolution, resolution)
        
        # Plotting the density
        plt.contourf(X, Y, density, levels=20, cmap='viridis')
        plt.colorbar(label='Density')
        plt.scatter(self.data[:, 0], self.data[:, 1], c='red', s=5, label='Data Points')
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.title(f'{self.kernel.capitalize()} Kernel Density Estimation')
        plt.legend()
        plt.show()
