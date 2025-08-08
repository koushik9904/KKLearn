import numpy as np
import matplotlib.pyplot as plt
import os

class PolynomialRegression:
    def __init__(self, degree=1, learning_rate=0.01, epochs=1000, regularization_param=0, regularization_type=None):
        self.degree = degree
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization_param = regularization_param
        self.regularization_type = regularization_type
        self.coefficients = None

    def fit(self, X, y, plot_dir=None):
        # Create polynomial features
        X_poly = self._create_polynomial_features(X)
        n, m = X_poly.shape
        self.coefficients = np.zeros(m)
        
        # Track metrics over iterations
        mse_history = []
        variance_history = []
        std_deviation_history = []
        
        for i in range(self.epochs):
            y_pred = np.dot(X_poly, self.coefficients)
            error = y_pred - y

            if self.regularization_type == 'L2':
                self.coefficients -= (self.learning_rate * (2/n) * np.dot(X_poly.T, error) 
                                      + 2 * self.regularization_param * self.coefficients)
            elif self.regularization_type == 'L1':
                self.coefficients -= (self.learning_rate * (2/n) * np.dot(X_poly.T, error) 
                                      + self.regularization_param * np.sign(self.coefficients))
            else:  # No regularization
                self.coefficients -= (self.learning_rate * (2/n) * np.dot(X_poly.T, error))
            # self.coefficients -= (self.learning_rate * (2/n) * np.dot(X_poly.T, error) + regularization_term)

            # Calculate metrics
            mse = self.mse(y, y_pred)
            variance = self.variance(y, y_pred)
            std_deviation = self.std_deviation(y, y_pred)
            
            mse_history.append(mse)
            variance_history.append(variance)
            std_deviation_history.append(std_deviation)

            # Save plots every 10 iterations
            if self.regularization_type is None and (i + 1) % 100 == 0 and plot_dir is not None:
                self._save_plot(X, y, i + 1, mse_history, variance_history, std_deviation_history, plot_dir)
            
        if self.regularization_type in ['L1', 'L2']:
            self._plot_final_curve(X, y)
    
    def _save_plot(self, X, y, iteration, mse_history, variance_history, std_deviation_history, plot_dir):
        # Predict values for plotting
        X_line = np.linspace(X.min(), X.max(), 100)
        y_line = self.predict(X_line)
        
        # Create subplots
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        ax = ax.ravel()  # Flatten the array for easier indexing

        # Plot the fitted line
        ax[0].scatter(X, y, color='blue', label='Training Data')
        ax[0].plot(X_line, y_line, color='red', label='Fitted Line')
        ax[0].set_xlabel('X')
        ax[0].set_ylabel('y')
        ax[0].legend()
        ax[0].set_title(f'Polynomial Regression Fit at Iteration {iteration}')
        
        # Plot MSE history
        ax[1].plot(range(1, iteration+1), mse_history, color='purple', label='MSE')
        ax[1].set_xlabel('Iteration')
        ax[1].set_ylabel('MSE')
        ax[1].legend()
        ax[1].set_title('MSE Over Iterations')
        
        # Plot variance history
        ax[2].plot(range(1, iteration+1), variance_history, color='orange', label='Variance')
        ax[2].set_xlabel('Iteration')
        ax[2].set_ylabel('Variance')
        ax[2].legend()
        ax[2].set_title('Variance Over Iterations')

        # Plot standard deviation history
        ax[3].plot(range(1, iteration+1), std_deviation_history, color='green', label='Standard Deviation')
        ax[3].set_xlabel('Iteration')
        ax[3].set_ylabel('Standard Deviation')
        ax[3].legend()
        ax[3].set_title('Standard Deviation Over Iterations')

        # Adjust layout
        plt.tight_layout()
        
        # Save the plot in the directory specific to the current degree
        plt.savefig(os.path.join(plot_dir, f'plot_iteration_{iteration}.png'))
        plt.close()

    def _plot_final_curve(self, X, y):
        # Predict values for plotting
        X_line = np.linspace(X.min(), X.max(), 100)
        y_line = self.predict(X_line)

        # Plot the fitted line
        plt.figure(figsize=(8, 6))
        plt.scatter(X, y, color='blue', label='Training Data')
        plt.plot(X_line, y_line, color='red', label=f'Fitted Line (Degree {self.degree})')
        plt.xlabel('X')
        plt.ylabel('y')
        plt.legend()
        plt.title(f'Final Polynomial Regression Curve (Degree {self.degree}, {self.regularization_type} Regularization)')
        plt.show()

    def predict(self, X):
        X_poly = self._create_polynomial_features(X)
        return np.dot(X_poly, self.coefficients)

    def _create_polynomial_features(self, X):
        # Generate polynomial features for the input data X
        X_poly = np.ones((X.shape[0], 1))  # Start with a column of ones (for beta_0)
        for i in range(1, self.degree + 1):
            X_poly = np.hstack((X_poly, np.power(X.reshape(-1, 1), i)))
        return X_poly

    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def variance(self, y_true, y_pred):
        return np.var(y_true - y_pred)

    def std_deviation(self, y_true, y_pred):
        return np.std(y_true - y_pred)

    def save_model(self, filename):
        np.save(filename, self.coefficients)

    def load_model(self, filename):
        self.coefficients = np.load(filename)
