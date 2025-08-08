# Statistical Methods in A.I - Assignment - 2
### KRISHNA KOUSHIK - 2022101036

## REPORT 

### 3.2 K-Means Clustering - Determining the Optimal Number of Clusters(kkmeans1)
![elbow_method](./figures/elbow58.png)

Looking at the above graph, we can conclude that the elbow point is at k=5. This is because the graph's elbow point value is at k=5, and the sharp initial drop in WCSS from k=1 to k=5 indicates a strong improvement in the model fit. After k=5, the rate of decrease in WCSS is very slow, and the appearance of diminishing returns with additional clusters confirms this conclusion. The graph clearly forms an elbow at k=5, where the curve flattens out, indicating that this is the ideal number of clusters. Selecting k=5 strikes a reasonable compromise between model fit and complexity, allowing for the capture of the data's core structure without going overboard.

---

### 4.2 Determine the Optimal Number of Clusters for 512-dimensions

`Evaluation of GMM classes`

__1. Custom GMM Class__

__Does the Class Work? Why?__

Later yes, the custom GMM class worked as expected, assuming that numerical stability is properly managed.Later yes, the custom GMM class worked as expected, assuming that numerical stability is properly managed. The class works because it has:

- __Correct initialization:__ The class initializes parameters such as means, covariances, and weights effectively. Initial means are chosen randomly and covariances are initialized to identity matrices.
- __Covariance Matrix Regularization:__ The class addresses numerical stability by adding a small regularization term to the covariance matrix if its determinant is zero. This ensures the matrix is invertible and prevents computational issues.
- __Log-Likelihood Calculation:__ The `getLikelihood()` method computes the log-likelihood of the data under the current model, which is used to check for convergence.

`Determining kgmm1`

To determine the optimal number of clusters for the 512-dimensional dataset using AIC, BIC, on plotting AIC and BIC vs K (number of clusters). The graph looks like:
![AIC_BIC_42](./figures/AIC_BIC.png)

From the scores obtained the minimum BIC value is achieved at k = 1 and the minimum AIC value is achieved at k = 1, I have taken the `kgmm1` as 1. On performing GMM with `kgmm1` the AIC and BIC scores are,

BIC score for kgmm1: 920997.2123762625

AIC score for kgmm1: 486147.0507705694

---

### 5.3 Data Analysis - Estimating k2
`Identifying what each of the new axes that are obtained from PCA represent `

PCA reduces the data to k dimensions where each new axis (principal component) represents a direction that maximizes variance and is a combination of the original features. The new k-dimensional space captures the most important data patterns, making it easier to analyze while preserving key information. PCA does the following:

1. __Maximizing Variance__: 
- The first principal component (PC1) has the most variance in the dataset. Similarly the next components (PC2, PC3, ..., PCk) capture the next highest variances, while remaining orthogonal to previous components.
- The transformed data in k dimensions consists of these k principal components. The resulting dataset will consist of k new axes (PC1, PC2, ..., PCk), each representing a direction of decreasing variance.

2. __Combination of Original Features__: 
- Each principal component is a linear combination of the original features. Each PC is a weighted sum of the original features. The weights (loadings) in the PCA transformation matrix show how much each original feature contributes to the component.

3. __New Feature Space__: 
- The transformed data represents the original data projected onto the new k-dimensional space defined by the principal components.

4. __Dimensionality Reduction__: 
- Reducing to k dimensions means the first k principal components capture the most significant patterns in the data, while ignoring less important variance.


`Visible patterns or clusters in 2D plot. Estimating the approximate number of clusters based on the plot.`

![2D_PCA_52](./figures/PCA_2D.png)


I would say that for the above plot in 2D, the data points appear to be spread pretty uniformly, but some clusters around specific regions form. Here's my approximation of the approximate number of clusters (k2):

- Dense groupings appear around the center, roughly around (0,0), and a few scattered points are around small groups or outliers.
- I count roughly 3 to 4 clusters based on visual density: one tight central cluster with a few less-dense little clusters toward the edges.

Thus, a rough k2 would probably be in the order of 3 to 4 clusters.


`Visible patterns or clusters in 3D plot. Estimating the approximate number of clusters based on the plot.`

![3D_PCA_52](./figures/PCA_3D.png)


Looking at the above 3D PCA plot:

- There appears to be a denser core in the center, with the occasional scattered outlier.
- The distribution of points appears more dense in 3D than in 2D, but still somewhat recognizable patterns may be observed.
- From this view, I see 3 distinct clusters although the central grouping might be sub-clusters.

Therefore, by using the 3D plot an approximation of k2 would be roughly 3 clusters.

---
### 6.1 K-Means Clustering Based on 2D Visualization
- The cost value for k=k2 obtained in kmeans is 4146.602156138888


### 6.2 PCA + K-Means Clustering
`Scree plot to identify the optimal number of dimensions for reduction`

![KMEANS_SCREE_62](./figures/scree_plot_6.2.png)

- Using the scree plot for the first 20 components shown above, I would determine the ideal number of main components to reduce dimensionality by looking for the "elbow point"—the point at which the explained variance begins to level out. Around the seventh component, when the line becomes quite flat and does not appear to drop significantly, my map about levels off.

- Therefore, it makes sense to keep approximately 7 principal components for the dimensionality reduction step in my script. It retains most of the important variance with almost no overfitting by retaining too many components.

`Determine the optimal number of clusters for the reduced dataset using the Elbow Method.`

![KMEANS_REDUCED_ELBOW_62](./figures/elbow_reduced.png)


- The elbow point in the graph is at k=5. Since the most significant elbow—where the WCSS (Within-Cluster Sum of Squares) decrease rate slows down—appears around k=4 or k=5. This is evident from the steep decline in WCSS from k=1 to k=5, indicating substantial improvements in explaining data variance.

- The curve starts to level off around k=4 or k=5, with a more gradual reduction in WCSS beyond k=4. After k=5, the curve flattens, suggesting additional clusters offer diminishing returns and may lead to overfitting.

- Thus, the optimal number of clusters is likely k=4 or k=5, balancing model complexity and WCSS reduction. Therefore, the kkmeans3 = 5.

---

### 6.3 - GMM Clustering Based on 2D Visualization
- The log liklihood for the model based on k2 from 2D visualisation is -1180.06789780441


### 6.4 - PCA + GMMs

To determine the optimal number of clusters for the reduced dataset as obtained in 6.2 using AIC or BIC, on plotting AIC and BIC vs K (number of clusters). The graph looks like:
![AIC_BIC](./figures/aic_bic_reduced.png)

From the scores obtained the minimum BIC value is achieved at k = 2 and the minimum AIC value is achieved at k = 9, I have taken the `kgmm3` as 2. On performing GMM with `kgmm3` the AIC and BIC scores are,

BIC score: 2648.6775402519943

AIC score: 2513.4465282235246

---

### 7.1 K- Means Cluster Analysis

To determine the best number of clusters (`kkmeans`) for the KMeans clustering, I utilized a key metric: the `Silhouette Score`. Here's an explanation of why this metric is appropriate for evaluating clustering coherence and meaningfulness:

- The __Silhouette Score__ measures how similar each data point is to its own cluster compared to other clusters. A higher Silhouette Score suggests that the clusters are more coherent.


__Choosing the Best `k`__

In my analysis, I compared values of `kkmeans1`, `k2` and `kkmeans3` using both the metrics, I selected the `k` as 3 this maximizes the Silhouette Score, indicating the most coherent, well-separated clusters and most distinct from one another.

The Silhouette Score for `kkmeans1`, `k2` and `kkmeans3`:

Silhouette Score for kkmeans1(=5): 0.025375337627929952

Silhouette Score for k2(=3): 0.03150376548263631

Silhouette Score for kkmeans3(=6): 0.01803555810319557

Best number of clusters (kkmeans): k2=3

---

### 7.2 GMM Cluster Analysis

To assess which value of k yields better results, I used  __log-likelihood__ to determine the most coherent and meaningful clustering. Here's why these metric is chosen and how it helps in selecting the optimal number of components for the Gaussian Mixture Model (GMM):

- __Log-likelihood__ measures how well the GMM fits the data. It calculates the probability of the observed data given the model parameters. A higher log-likelihood indicates that the model is more likely to have generated the observed data, suggesting a better fit.


__Choosing the Best `k`__

I calculated the log-likelihood for each GMM. The model with the highest log-likelihood was considered the best fit in terms of capturing the data distribution. 

The loglikehood and Silhouette Score for `kgmm1`, `k2` and `kgmm3`:

Liklihood for kgmm1(=1): -111233.52538528471

Liklihood Score for k2(=3): -98600.24400173375

Liklihood Score for kgmm3(=2): -101422.95141779707

k2 produces the most coherent clusters.

Best k(kgmm): k2=3

---

### 7.3 Sihouette for comparision

#### Cluster Comparison

- __K-Means with kkmeans = 3__: 
   - Sihouette Score for kmeans=0.03150376548263631
   

- __GMM with kgmm = 3__:
   - Sihouette Score for gmm=0.03284910295083639


#### Evaluation of Effectiveness

- The Sihouette score for `gmm` is greater than that of `kmeans`. According to the values, gmm clustering approach results in more meaningful groupings.This implies that GMM creates more cohesive clusters with semantically related words, and provides clearer separation between the clusters.

---

### 8 Hierarchical Clustering 
I have used 4 different linkages and 4 different distance metrics.

![d1](./figures/ward_euclidean.png)
![d2](./figures/single_euclidean.png)
![d3](./figures/average_euclidean.png)
![d4](./figures/complete_euclidean.png)

From above plots, I have decided that the ward linkage gives the best dendogram given the distance metric as the euclidean. The reasoning is as following:

- The Ward technique yields the clearest, most isolated clusters. The clusters appear more consistently sized and scattered as compared to earlier techniques. The data's hierarchical structure is more clearly seen thanks to the dendrogram.
- The chaining effect is avoided by Ward's method as opposed to single linkage.


To compare with the K-means and the GMM, I have used the metric that I have used in task 7 and the results are as below:
```
Comparison Results (Hierarchical vs KMeans and GMM):

Silhouette score for Hierarchical Clustering (kbest1=3): 0.03197817628506203
Silhouette score for Hierarchical Clustering (kbest2=3): 0.03197817628506203
Silhouette score for K-Means (kbest1=3): 0.03150376548263631
Silhouette score for GMM (kbest2=3): 0.03284910295083639

Best clusters for kbest1 is obtained by hierarchial clustering

Best clusters for kbest2 is obtained by gmm
```
---

### 9 PCA + KNN

Accuracy in the previous assignment with best {k, distance_metric} was: `0.2418`

The results now are:
```
Accuracy: 0.18394736842105264
Precision: 0.17674608495481697
Recall: 0.18394736842105258
f1-score: 0.17552842057875237
```
Some of the observations on potential reasons for the reduced accuracy as compared to the previous assignment:

1. __Loss of Information__: PCA might not preserve all crucial features for classification, resulting in a noticeable decline in accuracy and overall performance metrics.

2. __Dimensionality Reduction Artifacts__: PCA might map the data into a space that is less effective for KNN, leading to reduced classification performance.

Plot for inference times:

![inference](./figures/knn_reduced.png)

The reduced inference time for the lower-dimensional data is due to dimensionality reduction, which decreases the time required for distance calculations. This observation is based on the plot.

---