import numpy as np
import pandas as pd

class GMM:
    def __init__(self, n_components, max_iter=100, tol=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol

    def initialize_params(self, X):
        self.n_samples, self.n_features = X.shape
        self.weights = np.ones(self.n_components) / self.n_components
        self.means = X[np.random.choice(self.n_samples, self.n_components, replace=False)]
        self.covariances = np.array([np.eye(self.n_features)] * self.n_components)

    def fit(self, X):
        self.initialize_params(X)
        log_likelihoods = []

        for iteration in range(self.max_iter):
            # E-step: calculate membership probabilities
            responsibilities = self.e_step(X)

            # M-step: update the parameters
            self.m_step(X, responsibilities)

            # Compute log likelihood
            log_likelihood = self.getLikelihood(X)
            log_likelihoods.append(log_likelihood)

            if len(log_likelihoods) > 1 and np.abs(log_likelihoods[-1] - log_likelihoods[-2]) < self.tol:
                break

    def gaussian_pdf(self, X, mean, cov):
        n_features = X.shape[1]
        cov_det = np.linalg.det(cov)
        if cov_det == 0:
            cov += np.eye(X.shape[1])*1e-6
            cov_det = np.finfo(float).eps
        cov_inv = np.linalg.inv(cov)
        # sign, log_det_cov = np.linalg.slogdet(cov)
        diff = X - mean
        
        # Avoid calculating large exponents directly
        exponent = -0.5 * np.einsum('ij,jk,ik->i', diff, cov_inv, diff)
        norm_factor = -0.5 * (n_features * np.log(2 * np.pi) + np.log(cov_det))
        
        return np.exp(exponent + norm_factor)

    def e_step(self, X):
        resp = np.zeros((self.n_samples, self.n_components))

        for i in range(self.n_components):
            resp[:, i] = self.weights[i] * self.gaussian_pdf(X, self.means[i], self.covariances[i])

        resp_sum = resp.sum(axis=1, keepdims=True)
        resp /= resp_sum
        return resp

    def m_step(self, X, responsibilities):
        N_k = responsibilities.sum(axis=0)

        self.weights = N_k / self.n_samples
        self.means = np.dot(responsibilities.T, X) / N_k[:, np.newaxis]

        self.covariances = np.zeros((self.n_components, self.n_features, self.n_features))
        for i in range(self.n_components):
            X_shifted = X - self.means[i]
            self.covariances[i] = np.dot(responsibilities[:, i] * X_shifted.T, X_shifted) / N_k[i]

    def getParams(self):
        return {
            'weights': self.weights,
            'means': self.means,
            'covariances': self.covariances
        }

    def getMembership(self, X):
        return self.e_step(X)

    def getLikelihood(self, X):
        likelihood = 0

        for i in range(self.n_components):
            likelihood += self.weights[i] * self.gaussian_pdf(X, self.means[i], self.covariances[i])

        return np.sum(np.log(likelihood))


# Example usage
if __name__ == "__main__":
    from sklearn.datasets import make_blobs

    # Generate a random dataset with 512 dimensions
    # X, _ = make_blobs(n_samples=1000, n_features=512, centers=4, cluster_std=1.0, random_state=42)
    df = pd.read_feather('../../data/external/word-embeddings.feather')
    X = np.stack(df['vit'].values)
    # Instantiate and fit our custom GMM class
    gmm_custom = GMM(n_components=4)
    gmm_custom.fit(X)

    # Get parameters
    print("Custom GMM params:", gmm_custom.getParams())

    # Get membership probabilities
    # membership = gmm_custom.getMembership(X)
    # print("Membership shape:", membership.shape)

    # Get log-likelihood of the dataset
    likelihood = gmm_custom.getLikelihood(X)
    print("Log-likelihood:", likelihood)
