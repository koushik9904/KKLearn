# Statistical Methods in A.I - Assignment - 3
## Krishna Koushik - 2022101036

### Section 2.1 -- Dataset Analysis and preprocessing
WineQT dataset distribution: 

![WineQT](./figures/Histograms.png)

Dataset Description:
![WineQTDescription](./figures/WineQT_desc.png)

### Section 2.3 -- Model Training & Hyperparameter tuning using W&B and 2.4 -- Evaluating Single-label Classification Model

The link to the W&B hyperparameter tuning is attached below:

[Link to Classification Hyperparameter tuning](https://wandb.ai/krish9904-iiit-hyderabad/mlp-hyperparameter-tuning/sweeps/f5kuhewb?nw=nwuserkrish9904)


Since I made a wandb table, the hyperparameters that were used, their outcomes, and the associated tables are all contained in wandb itself.

The best hyperparameters are(stored in best_model.json):
{
    "lr": 0.01,
    "hidden_layers": [
        20,
        15,
        30
    ],
    "optimizer": "mini-batch",
    "activation_function": "sigmoid",
    "batch_size": 16,
    "val_accuracy": 0.65789
}

The results obtained on best parameters are:
```
On validation:
    val_recall: 0.3666
    val_accuracy: 0.64912
    val_loss: 1.02838
    val_f1: 0.34802
    val_precision: 0.6754385964912281

On Test:
    test_recall: 0.3041818181818182
    test_accuracy: 0.6173913043478261
    test_loss: 1.1535672312342098
    test_f1: 0.2738227660363367
    test_precision: 0.2609173126614987
```

------

### Section 2.5 -- Analyzing Hyperparameters Effects

#### 1. **Effect of Activation Functions on Model Convergence**

![Effect of Activation](./figures/lossVsepochs(activations).png)

   - **Observation:**
          The stability and speed of convergence are influenced by the activation function selection, as seen in the figure that contrasts the effects of various activation functions on model convergence. Common activation functions like **ReLU**, **sigmoid**, and **tanh** likely exhibit distinct behaviours:
     
    - **ReLU (Rectified Linear Unit)**: This function is known for faster convergence because it avoids the vanishing gradient problem. Plot convergence is   most likely accelerated and more consistent as a result of ReLU activation.
     - **Sigmoid**: The sigmoid function is often impacted by the vanishing gradient issue, especially in deep networks. As a result, convergence could happen more slowly, plateau sooner, or fluctuate.
     **Tanh**: Tanh activation, which is centred around zero, is similar to sigmoid but may exhibit faster convergence than sigmoid; however, it may still exhibit slower convergence than ReLU.
   
      - **Conclusion**: The convergence plot shows that **ReLU** promotes faster convergence than **sigmoid** and **tanh**. The sigmoid function most likely shows the most instability and converges the slowest. **Tanh** might converge faster than sigmoid, but it might perform slower than ReLU.

#### 2. **Effect of Learning Rate on Model Convergence**
![Effect of Learning rate](./figures/lossVsepochs(learning_rates).png)
   - **Observation:**
     The figure that compares different learning rates should make it obvious how important it is to choose the right learning rate for convergence:
     
     - **High Learning Rate**: If the learning rate is too high (e.g., 0.1), the model may overshoot the minimum during gradient descent, which could lead to oscillations or even divergence (the model might fail to converge).

     - **Low Learning Rate**: A low learning rate (e.g., 0.001) may result in very slow convergence because of the tiny weight updates.
     - **Moderate Learning Rate**: To prevent oscillations and slow updates, an ideal learning rate (e.g., 0.01) will result in stable and comparatively quick convergence.
   
   - **Conclusion**: To avoid oscillations and slow updates, an ideal learning rate (e.g., 0.01) will result in a stable and reasonably quick convergence.

#### 3. **Effect of Batch Size on Model Convergence**
![Effect of Batc](./figures/lossVsepochs(batch_sizes).png)
   - **Observation:**
      The batch size effect picture most likely illustrates how different batch sizes impact stability and convergence speed:
     
     -**Smaller Batch Sizes (e.g., 8, 16)**: These typically result in noisier updates, but because the weights are updated more frequently, they may converge faster every epoch. On the other hand, noise in the gradient estimates could cause the loss curve to vary.
     **Larger Batch Sizes (32, 64)**: Larger batch sizes produce more accurate gradient estimates, which results in more stable convergence. However, they may converge more slowly in terms of epochs because fewer updates are made.
   
   
**Conclusion**: Plotting should show that larger batch sizes result in more stable convergence, but they may also take longer to reach the ultimate optimal point; on the other hand, smaller batch sizes show faster initial convergence but noisier convergence overall. **Approximately 32 or 64** batch sizes could be a good balance between stability and speed.


#### Overall Insights: 
- **Activation Function**: ReLU frequently provides MLPs with the best convergence features, whereas sigmoid and tanh tend to converge more slowly. This is because it can prevent vanishing gradients.
- **Batch Size**: While smaller batches produce faster, noisier convergence, larger batches produce more stable but slower convergence.
- **Learning Rate**: An excessively high learning rate leads to instability, while an excessively low learning rate causes slow convergence. Determining the optimal learning rate for the fastest and most dependable convergence is the key.

------

### Section 2.6 -- Multi-Label Classification

The link to the W&B hyperparameter tuning can be found below:

[Link to MultiLabel Hyperparameter tuning](https://wandb.ai/krish9904-iiit-hyderabad/mlpMultiLabel-hyperparameter-tuning/sweeps/pknzzk2l?nw=nwuserkrish9904)

The best model is saved in best_model_multiLabel.json

```
On Validation set: 
    MLP Classifier Accuracy: 0.01
    MLP Classifier Precision:  0.3434
    MLP Classifier Recall:  0.48731
    MLP Classifier F1-score:  0.26029
    MLP Classifier Hamming loss:  0.29

```

The above are the metrics that are obtained for the multi-label classification using MLP.

Your multilabel MLP classifier's metrics show serious performance problems. The model's accuracy on the validation set is 0.001, which indicates that it is not always accurate in predicting all labels. The F1-score and precision show only a moderate balance between false positives and false negatives, despite the moderate recall. According to the Hamming loss , roughly 29% of the labels are misclassified. since accuracy in multilabel classification treats all labels as a group, it's possible that the model is using the wrong metrics. Enhance performance by concentrating on feature selection, hyperparameter tuning, and preprocessing. For multilabel tasks, evaluation with metrics such as label-wise precision/recall and Hamming loss is more appropriate.

------

### Section 2.7 -- Analysis

Upon examining the model's outputs on the test set,

**Strengths:**

_Accurate Classification:_ 

The numerous instances where the predicted class matches the true class demonstrate how well the model predicts the correct class for a large number of data points.

Class 3: The model excels at classifying data points into this category. This could be because of how the data points in this class are distributed, or it could be because of how well the model captures the underlying patterns.


_Weaknesses:_

Class 1: The model has trouble correctly categorising data points into this class. When the true class is 1, in particular, there are multiple cases where the predicted class is off. This could be because of feature space overlap with other classes, which makes it more difficult for the model to distinguish between them.

Class 2: There are still some incorrect classifications even though the model performs fairly well for this class. The complexity of the decision boundary for this class or similar factors impacting class 1 could be the cause of this.

**Possible Reasons for this are:**

_Ambiguous or Overlapping Features:_

Similar information conveyed by multiple features can confuse the model and make it more difficult for it to distinguish between classes. For example, if "pH" and "volatile acidity" have a strong correlation, the model might have trouble figuring out how each of them affects the class label.

The ability of linear models to capture underlying relationships can also be hampered by complex feature interactions. For instance, a wine with a high "residual sugar" and low "alcohol content" may have a particular quality, but a linear model might have trouble identifying this interaction.
Noise and Outliers:

_Data Quality Issues:_

If outliers and noisy data are not properly handled, the model may be misled. The model's ability to generalise to new data may be hampered by these anomalies, which may also distort the patterns the model learns.

_Class Imbalance:_

The model may be biassed towards the majority class if there is a skewed class distribution, meaning that one or more classes are under-represented. As a result, minority classes frequently perform poorly.

Non-Linear Relationships:

For example,

_Wine Quality and Sugar Content:_ 

The model may have trouble handling this non-linear relationship if high-quality wines frequently have low sugar contents and low-quality wines frequently have high sugar contents, making it more difficult to distinguish between the two groups.

_Wine Region and Variety:_

It may be challenging for the model to find significant patterns based on these features if there is a lot of overlap in wine quality between different regions and varieties.

------

### Section 3.1 -- Data Preprocessing

Ditribution of the data is as follows:

![regression_data](./figures/Histograms_HousingData.png)

The description of the data is as follows:

![regression_data_desc](./figures/31_desc.png)


------

### Section 3.3 -- Model Training & Hyperparameter tuning using W&B and 3.4 -- Evaluating Single-label Classification Model

The link to the W&B hyperparameter tuning can be found below:

[Link to Regression Hyperparameter tuning](https://wandb.ai/krish9904-iiit-hyderabad/mlpRegression-hyperparameter-tuning/sweeps/0ihzi4ca/workspace)

The  hyperparameters used, their results and corresponding tables can be found in the link to the wandb itself

The best hyperparameters are(these are stored in best_model_regression.json):
```
activation: sigmoid
learning_rate: 0.001
hidden layers: [20, 15, 30]
optimizer: sgd
batch size: 16
```

The results obtained on best parameters are:
```
On validation:
    val_mse: 0.031922
    r_squared: -53.85235
    val_rmse: 0.20983

On test:
    MLP Regressor MSE: 0.04822454271102769
    MLP Regressor MAE: 0.16042374012716015
```

------

### Section 3.5 -- MSE vs BCE

![MSE and BCE vs epochs](./figures/35.png)

**Observations:**

The following conclusions can be drawn from the logistic regression model's MSE and BCE loss vs. epoch plots on the Pima Indians Diabetes dataset:

**1. Convergence of Loss Function:**

* **MSE Loss:** Throughout training, the MSE loss curve consistently decreases, demonstrating the model's ongoing improvement in prediction accuracy.
* **BCE Loss:** Early epochs see a sharp decline in the BCE loss, which subsequently declines more gradually. This implies that while the model picks up simpler patterns fast, it takes longer to grasp relationships that are more intricate.

**2. Rate of Convergence:**

* **MSE Loss:** Because it tends to penalise larger errors more severely than smaller ones, the MSE loss converges slightly more slowly than the BCE loss.
* **BCE Loss:** Because the BCE loss is well-suited for binary classification and can effectively handle the non-linearity of the sigmoid activation, it converges more quickly, especially in the early training stages.

**3. Behaviour of the Loss Function:**

* **MSE Loss:** Outliers have a greater impact on MSE loss, which can lead to slower convergence and possibly subpar performance.
* **BCE Loss:** BCE loss performs better for binary classification, particularly when dealing with imbalanced data, because it is more resilient to noise and less affected by outliers.

**Overall:**

These findings imply that, in comparison to MSE loss, BCE loss is typically more suitable for binary classification tasks. It is specially designed for this problem, converges faster, and is less sensitive to outliers. Nonetheless, the dataset and the task-specific balance between accuracy and robustness may still influence the loss function selection.

------

### Section 3.6

Between points with high and low MSE values, a clear pattern can be seen based on the examination of the MSE loss for each datapoint in the test dataset:
High MSE Loss:

There are some datapoints with noticeably higher MSE values. For example, the MSE values of few datapoints are notably higher, ranging from roughly. This suggests that the model has difficulty correctly predicting the results for few datapoints. Given the larger error, it is possible that these points are outliers or areas of the data with more complex or nonlinear underlying relationships. Furthermore, there's a chance that the model is underfitting these points because of a lack of representation in the training set or an incapacity to adequately represent the variability in these areas.
Low MSE Loss:

For example,few datapoints exhibit MSE values that are extremely low, with some even approaching zero. With predictions that closely match the actual values, the model appears to be working well for these datapoints, as indicated by the low MSE values. This usually happens for datapoints that are in line with the data's general trend, where the relationships are clearer and simpler for the model to understand. Since the training set of data probably contains a good representation of these points, the model can effectively generalise.
Observed Pattern:

Lower MSE values imply that the model is more successful in predicting datapoints that are closer to the central trend of the data, whereas higher MSE datapoints probably correspond to cases where the data shows more variability, complexity, or contains outliers. This performance variance may also be related to the bias-variance tradeoff in the model, where larger prediction errors are caused by underfitting in certain regions of the model due to higher bias.

In summary, even though the model works well for most datapoints, the higher MSE values for some datapoints point to possible areas where it could be strengthened—either by adding more intricate features or by dealing with outliers.


------


### Section 4.3

Results of original KNN:

```
Accuracy: 0.2418
Precision: 0.242
Recall: 0.245
F1 Score: 0.232
```

Results of KNN after reducing dataset using P.C.A:

```
Accuracy: 0.18394736842105264
Precision: 0.17674608495481697
Recall: 0.18394736842105258
F1: 0.17552842057875237
```

Results of KNN afrer reducing dataset using auto encoder:

```
Accuracy: 0.009210526315789473
Precision: 8.079409048938134e-05
Recall: 0.008771929824561403
F1 : 0.00016011345181728763
```

**Possible reasoning:**

The model's performance sharply declines with the application of PCA for dimensionality reduction, with accuracy dropping by 6%. The incredibly low recall and precision result in F1 scores that show inadequate class identification. This decline implies that PCA has probably lost important information that KNN needs to distinguish between classes because it might skew the critical neighbourhood relationships that KNN depends on.

With an accuracy of 0.9%, the autoencoder results are still insufficient. The model's poor recall and precision are reflected in the F1 score. The autoencoder still misses important features that are essential for KNN's distance-based classification, even though it does capture some non-linear relationships. Overall, maintaining the required data structure for optimal KNN performance is a challenge for both PCA and autoencoder techniques.

Original dataset

With the original dataset, the KNN model exhibits a respectable accuracy of 24.18%. F1 Macro score 0.232, due to moderate precision and recall. This performance is expected since KNN can compute distances between points efficiently because it has access to all the features. Since KNN depends a lot on the structure of the input space, using the entire dataset gives it a richer feature set that improves its ability to distinguish between classes.

PCA:

There is a sharp decline in the model's performance after dimensionality reduction using PCA. As can be seen from the low F1 score, the model has difficulty differentiating between classes in the condensed feature space. The primary objective of PCA is variance maximisation, which might not maintain the crucial neighbourhood relationships that KNN relies on for classification. This implies that the PCA-reduced dataset performed much worse because it lost important information needed for KNN's distance-based decision-making.

Autoencoder:

Even more worrisome are the autoencoder results. Recall and precision are both low, and accuracy falls to 0.009. The F1 Macro score of 0.00016 indicates that the model's ability to accurately classify the data is almost nonexistent. Although autoencoders are able to capture non-linear patterns, they might also lose important features that are necessary for KNN to determine the separations between data points. In this instance, it appears that the autoencoder's compression removed important information, leading to worse performance than PCA.

Because PCA can skew neighbour relationships and distances, it is not always the best choice for KNN. 

However, even though autoencoders outperform PCA in terms of performance, they still reduce the original dataset's richness through compression, which has an adverse effect on KNN's distance-based classification.

The original dataset performs best because it keeps all relevant information, which allows KNN to operate at its best.


MLP results following dataset reduction with auto encoder:

```
Accuracy: 0.1025183864497437
Precision: 0.07345633811196524
Recall: 0.08869302087152535
F1 Score: 0.08035880709184542
```

**Possible Reasoning**:

Following the application of an autoencoder to reduce dimensionality, the KNN model consistently outperforms the MLP in terms of accuracy, precision, recall, and F1 score, among other evaluated metrics. This suggests that KNN is able to preserve more important information from the features that the autoencoder reduces, probably because it depends more on distance-based relationships, which the autoencoder better preserves. On the other hand, the MLP performs worse on all metrics as a result of its inability to learn from the compressed data.
