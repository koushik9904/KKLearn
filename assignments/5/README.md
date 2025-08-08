# Statistical Methods in A.I - Assignment - 5
## Krishna Koushik - 2022101036

## Section - 2: KDE
### Section 2.1: KDE class

The following are included in the KDE class:

- Hyperparameters for triangle, box, Gaussian, and kernels.
- Fit the data function.
- The density at any given place x is returned by the predict function.
- For 2D data, visualise the function that graphs the density against the data.

### Section 2.2: Synthetic Data Generation

The synthetic data that is generated looks like:

![Synthetic Data](./figures/2_1.png)

### Section 2.3: KDE vs GMM

Comparision between KDE and GMM for k=2

![KDE vs GMM(2)](./figures/2_3.png)

When we fit the GMM with different number of components, the plots are:

![GMM fit 1](./figures/2_3_gmm_1.png)
![GMM fit 2](./figures/2_3_gmm_2.png)
![GMM fit 3](./figures/2_3_gmm_3.png)

While the GMM model offers a more "primitive" density estimate that falls short of capturing the intricacy of the data distribution, the KDE model in Image 1 offers a smooth and continuous density estimate that successfully captures the overall circular nature of the data points, with intensity levels denoted by the blue contours. The GMM becomes more flexible and more in line with the actual data structure as the number of components rises from three to five. The gains become negligible after three or four components, though, indicating that employing five could result in overfitting. In contrast to GMM models, which need that the number of components be defined, the KDE model consistently fits the data effectively, finding a suitable balance between smoothness and detail, and relying less on parameter selection. This is consistent with GMMs' propensity to fit elliptical data more accurately than spherical distributions.

## Section - 3: HMMs
### Section 3.1: Speech Digit Recognition

In this task, we constructed a Hidden Markov Model (HMM) to identify spoken digits from audio recordings using the Free Spoken Digit Dataset.

### Section 3.2: Dataset

The Free Spoken Digit Dataset, which contains audio recordings of the numbers 0–9—300 recordings for each digit, for a total of 3000 recordings—was used for this job. Mel-Frequency Cepstral Coefficients (MFCC) were extracted from the.wav files using the `librosa` package, and these features were then used as inputs to train the HMM models. The plot that resulted from visualising the MFCC features as a heatmap looked like this:

![GMM fit 4](./figures/3_1.png)

Several significant patterns that demonstrate why HMMs are a good fit for this voice recognition job may be seen by looking at the MFCC heatmap. Notably, there are discrete phonetic segments and a clear temporal structure throughout the time steps (x-axis), which is ideal for HMMs' capacity to represent sequences through state transitions. A hierarchical representation of speech features is produced by the higher coefficients (rows 6–12) displaying more subtle variations (primarily green), while the lower coefficients (especially rows 0-1) show strong energy patterns (dark purple and bright yellow), which correspond to fundamental frequency components. Because each state can record distinct combinations of these MFCC values, this hierarchical structure is perfect for hidden state modelling in HMMs. The fluctuating levels throughout time correspond to distinct phonetic states that may be efficiently modelled by HMMs through the use of emission probabilities (acoustic variations) and state transitions (temporal progression). HMMs are a logical choice for representing and identifying spoken digits because of the MFCC patterns and their Markov property, which mimics the way nearby speech sounds impact one another.

### Section 3.3: Model Architecture

I implemented the HMM architecture in this challenge using the `hmmlearn` library. For every ten digits, a different HMM model was trained using the corresponding MFCC features. We assessed each HMM model on the test sample in order to make predictions, and we chose the digit that corresponded to the model that generated the highest probability.

We calculated the proportion of accurately categorised digits in the test set using recognition accuracy as the assessment parameter.

The following are the outcomes of applying this metric to the test set:

```bash
Recognition accuracy on test set: 86.33%
```

Then we have recorded audio for each digit and then tested it using the model. The results are:
```bash
True digit: 0, Predicted digit: 5
True digit: 1, Predicted digit: 0
True digit: 2, Predicted digit: 3
True digit: 3, Predicted digit: 2
True digit: 4, Predicted digit: 4
True digit: 5, Predicted digit: 1
True digit: 6, Predicted digit: 7
True digit: 7, Predicted digit: 9
True digit: 8, Predicted digit: 6
True digit: 9, Predicted digit: 8
Accuracy on own recordings: 0.10
```
It is evident from the observations that the model had trouble correctly predicting the digits, Because only one prediction out of ten was accurate, the overall accuracy was 0.1. However, considering the model's propensity to predict the same small group of digits, this result does not engender confidence that it would do better on a larger, comparable dataset.

Differences in recording conditions, including background noise or different microphone quality, which were probably not included in the training data, could be the reason why the model was unable to identify digits in recordings of people's voices. The model overfitted to the particular acoustic properties of the Free Spoken Digit Dataset since the training set included pre-recorded samples from that dataset. When there are variations in pronunciation, accent, or recording conditions, this overfitting hinders the model's capacity to generalise to new data.








Several significant findings on the generalisation of the RNN model can be obtained by looking at the Model Performance vs. Sequence Length plot: Around a sequence length of 16, which falls within the range of its training data (1-16 bits), the model exhibits near-zero MAE, demonstrating remarkable performance. However, as the sequence length deviates in either direction from this ideal range, performance quickly deteriorates. The model has comparatively high error rates for shorter sequences (lengths 1–5), peaking at sequence length 3, indicating difficulties with extremely short sequences. Significantly, error rises linearly with sequence length for sequence lengths more than 16 bits (beyond the training distribution), with an MAE of roughly 8 for 32-bit sequences. The model has successfully learnt to count bits within its training range, but it has trouble generalising to longer sequences, as evidenced by this consistent performance drop. This suggests that the RNN's ability to retain precise bit count information over long sequences is limited.

