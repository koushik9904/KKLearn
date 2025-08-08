import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt

class gmm():
    def __init__(self, k) -> None:
        self.k = k
        self.mus = []
        self.covariances = []
        self.coefficients = []
        self.responsibilties = []

    def initialize(self, X_train):
        n_samples, n_features = X_train.shape
        self.mus = X_train[np.random.choice(n_samples, self.k, replace=False)]
        self.covariances = np.array([np.eye(n_features) for _ in range(self.k)])
        self.coefficients = np.ones(self.k) / self.k
    
    def getLikelihood(self, X_train):
        liklihood = 0
        for k in range(self.k):
            liklihood += self.coefficients[k]*self.gaussian_pdf(X=X_train, mean=self.mus[k], cov = self.covariances[k])
        
        return np.sum(np.log(liklihood))

    def gaussian_pdf(self, X, mean, cov, regularization=1e-6):
        n = X.shape[1]
        diff = X - mean

        # Add regularization to the diagonal of the covariance matrix
        cov += np.eye(cov.shape[0]) * regularization

        # Compute the determinant and inverse of the regularized covariance matrix
        cov_det = np.linalg.det(cov)
        if cov_det == 0:
            cov += np.eye(X.shape[1])*1e-6
            cov_det = np.finfo(float).eps
        cov_inv = np.linalg.inv(cov)
        cov_det = max(cov_det, 1e-12)

        # Calculate the log of the normalization factor to avoid overflow
        log_normalization_factor = -0.5 * (n * np.log(2 * np.pi) + np.log(cov_det))

        # Calculate the exponent term using the log to avoid overflow
        exponent_term = -0.5 * np.sum(np.dot(diff, cov_inv) * diff, axis=1)

        # Return the log of the PDF, which is more numerically stable
        log_pdf = log_normalization_factor + exponent_term

        # Exponentiate to get the PDF values
        return np.exp(log_pdf)


    def fit(self, X_train, max_iterations = 200):
        self.initialize(X_train)

        old_logliklihood = -1*np.inf

        for i in range(max_iterations):
            #E-step
            self.responsibilties = np.zeros((X_train.shape[0], self.k))
            for k in range(self.k):
                self.responsibilties[:, k] = self.coefficients[k]*self.gaussian_pdf(X=X_train, mean=self.mus[k], cov=self.covariances[k])
            
            total_sum = np.sum(self.responsibilties, axis=1).reshape(-1, 1)
            total_sum = np.where(total_sum == 0, 1e-12, total_sum)  # Avoid division by zero

            self.responsibilties /= total_sum

            #M-step
            Nk = np.sum(self.responsibilties, axis=0)
            self.mus = np.dot(self.responsibilties.T, X_train)/Nk.reshape(-1, 1)
            for k in range(self.k):
                self.covariances[k] = np.dot(self.responsibilties[:, k]*(X_train - self.mus[k]).T, (X_train - self.mus[k]))/Nk[k]

            self.coefficients = Nk/np.sum(Nk)

            #logliklihood calculation
            new_logliklihood = self.getLikelihood(X_train)
            if abs(new_logliklihood - old_logliklihood) < 0.001:
                break
            old_logliklihood = new_logliklihood
    
    def getParams(self):
        return self.coefficients, self.mus, self.covariances

    def getMembership(self):
        return self.responsibilties
    
    def calculate_aic_bic(self, X_train):
        # Calculate log-likelihood
        log_likelihood = self.getLikelihood(X_train)
        print(log_likelihood)
        # Number of features (dimensions) and samples
        n_samples, n_features = X_train.shape

        # Number of parameters in the model
        n_parameters = self.k * (n_features + (n_features * (n_features + 1)) // 2) + (self.k - 1)

        # AIC = 2 * p - 2 * log(L)
        aic = 2 * n_parameters - 2 * log_likelihood

        # BIC = p * log(n_samples) - 2 * log(L)
        bic = n_parameters * np.log(n_samples) - 2 * log_likelihood

        return aic, bic

    def predict(self):
        clusters = np.argmax(self.responsibilties, axis = 1)

        return clusters

    
# Example usage
if __name__ == "__main__":
    from sklearn.datasets import make_blobs

    # Generate a random dataset with 512 dimensions
    # X, _ = make_blobs(n_samples=1000, n_features=512, centers=4, cluster_std=1.0, random_state=42)
    df = pd.read_feather('../../data/external/word-embeddings.feather')
    X = np.stack(df['vit'].values)
    # Instantiate and fit our custom GMM class
    gmm_custom = gmm(k=5)
    gmm_custom.fit(X)

    # Get parameters
    print("Custom GMM params:", gmm_custom.getParams())

    # Get membership probabilities
    membership = gmm_custom.getMembership()
    print("Membership shape:", membership.shape)

    # Get log-likelihood of the dataset
    likelihood = gmm_custom.getLikelihood(X)
    print("Log-likelihood:", likelihood)

    # aic_values = []
    # bic_values = []
    # cluster_range = range(1, 21)

    # # Try different values of k (number of clusters)
    # for k in cluster_range:
    #     gmm_model = gmm(k=k)
    #     # gmm_model = GaussianMixture(n_components=k, random_state=42)
    #     gmm_model.fit(X)
    #     # aic, bic = gmm_model.aic(X), gmm_model.bic(X)
    #     aic, bic = gmm_model.calculate_aic_bic(X_train=X)
    #     aic_values.append(aic)
    #     bic_values.append(bic)
    #     print(f'k={k}: AIC={aic}, BIC={bic}')

    # # Plot AIC and BIC values
    # plt.figure(figsize=(8, 6))
    # plt.plot(cluster_range, aic_values, label='AIC', marker='o')
    # plt.plot(cluster_range, bic_values, label='BIC', marker='o')
    # plt.xlabel('Number of Clusters (k)')
    # plt.ylabel('Criterion Value')
    # plt.title('AIC and BIC vs Number of Clusters')
    # plt.legend()
    # plt.grid(True)
    # plt.show()
