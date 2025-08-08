# Assignment 1 Report
### Name: Krishna Koushik
### Roll No: 2022101036
## KNN
### Exploratory Data Analysis

I have made a histogram to show that the data is not dispersed evenly in order to assess whether the data is spread evenly.
![Histogram](./figures/histogram.png)


I've also created a box plot to help find outliers. We could observe the features with the outliers from the box plot below.

![Box Plot](./figures/boxplot.png)
Those with the highest number of outliers in the graph above are:

- speechiness
- danceability
- tempo
- instrumentalness
- loudness
- liveliness
- Duration

In order to illustrate how each feature relates to the others, I have also made a heat map. Every attribute has the strongest degree of association with itself, as expected. We are able to identify which attribute would be most useful in categorising the track genre by looking at the other associations.
![HeatMap](./figures/heatmap.png)



I started by making a vectorised KNN class named KNN. For the first experiments, I used the euclidean distance measure and K = 5. 

Then, in order to fine-tune the hyperparameters, I assessed K values ranging from 1 to 20. I chose the three distance metrics one by one for each k. I have the best model for K = 16 and Distance Metric = "Manhattan". The ranking of 1 to 10 for best {k, distance metric} is printed in terminal, whose image is given below:
![Best K and distance Metric](./figures/hyperparameter_tuning.png)

The best accuracy I got is: `0.2418` for K = 16

Also the graph of K vs accuracy for Best distance metric is plotted which is shown below.
![K vs Accuracy](./figures/kVsaccuracy.png)

#### Inference Time Comparison for KNN Models (Bar Graph)

Initial KNN: This model has a relatively high inference time, around 110 seconds.
Best KNN: This model has the highest inference time, over 120 seconds. Though it take more time than previous one, it is more accurate.
Default KNN: This model has the lowest inference time, under 20 seconds. The default KNN model, which is from sklearn module is fastest of all three

#### Inference Time vs. Train Dataset Size for KNN Models (Line Graph)

Best KNN: The inference time increases linearly with the training dataset size, showing the highest increase compared to other models. This indicates that the complexity of the best KNN model significantly impacts its scalability.
Optimized KNN: This is similar to previous but relatively less time and leass accuracy.
Default KNN: The inference time for the default KNN model is the lowest across all dataset sizes. It increases at a much slower rate compared to the other two models, suggesting better scalability with larger datasets.

We are also given a second dataset, on which, the measures I am got are mentioned below:

```
Accuracy: 0.244
Precision: 0.242
Recall: 0.245
F1 Score: 0.232
```
The model might be having trouble with class imbalances or distributional changes between the training and fresh datasets, as indicated by the drop in accuracy along with relatively balanced precision and recall and a higher F1 Score. Given the high F1 Score, it's possible that the model is still picking up on some important patterns.


## Regression
```

Degree | Train MSE | Test MSE | Train Variance | Test Variance | Train Std | Test Std
     1 |    0.3736 |   0.2547 |         0.3736 |       0.2533 |   0.6112 |  0.5033
     2 |    0.2563 |   0.1048 |         0.2563 |       0.1046 |   0.5062 |  0.3234
     3 |    0.1424 |   0.0739 |         0.1423 |       0.0731 |   0.3772 |  0.2703
     4 |    0.1426 |   0.0661 |         0.1425 |       0.0654 |   0.3776 |  0.2557
     5 |    0.0868 |   0.0573 |         0.0867 |       0.0556 |   0.2945 |  0.2358
     6 |    0.0882 |   0.0586 |         0.0882 |       0.0567 |   0.2970 |  0.2382
     7 |    0.0580 |   0.0505 |         0.0580 |       0.0487 |   0.2408 |  0.2207
     8 |    0.0578 |   0.0513 |         0.0577 |       0.0495 |   0.2403 |  0.2225
     9 |    0.0406 |   0.0416 |         0.0405 |       0.0404 |   0.2013 |  0.2009
    10 |    0.0398 |   0.0408 |         0.0397 |       0.0396 |   0.1993 |  0.1991
    11 |    0.0300 |   0.0315 |         0.0300 |       0.0309 |   0.1731 |  0.1757
    12 |    0.0293 |   0.0297 |         0.0293 |       0.0293 |   0.1712 |  0.1711
    13 |    0.0240 |   0.0225 |         0.0240 |       0.0224 |   0.1549 |  0.1496
    14 |    0.0237 |   0.0209 |         0.0237 |       0.0208 |   0.1540 |  0.1444
    15 |    0.0211 |   0.0163 |         0.0211 |       0.0163 |   0.1452 |  0.1277
    16 |    0.0211 |   0.0152 |         0.0211 |       0.0152 |   0.1452 |  0.1234
    17 |    0.0201 |   0.0128 |         0.0200 |       0.0127 |   0.1415 |  0.1128
    18 |    0.0202 |   0.0123 |         0.0202 |       0.0122 |   0.1422 |  0.1104
    19 |    0.0200 |   0.0113 |         0.0200 |       0.0110 |   0.1413 |  0.1051
    20 |    0.0202 |   0.0112 |         0.0202 |       0.0109 |   0.1422 |  0.1043

The degree that minimizes the error on the test set is 20 with an MSE of 0.0112.

```

## Regularisation
```

Degree | Train MSE | Test MSE | Train Variance | Test Variance | Train Std | Test Std
     1 |    0.2229 |   0.1475 |         0.2229 |       0.1475 |   0.4721 |  0.3840
     2 |    0.0258 |   0.0128 |         0.0257 |       0.0123 |   0.1603 |  0.1111
     3 |    0.0235 |   0.0125 |         0.0235 |       0.0118 |   0.1532 |  0.1088
     4 |    0.0124 |   0.0077 |         0.0124 |       0.0074 |   0.1114 |  0.0860
     5 |    0.0133 |   0.0082 |         0.0133 |       0.0079 |   0.1152 |  0.0890
     6 |    0.0127 |   0.0081 |         0.0127 |       0.0080 |   0.1126 |  0.0897
     7 |    0.0129 |   0.0083 |         0.0129 |       0.0083 |   0.1135 |  0.0910
     8 |    0.0134 |   0.0091 |         0.0134 |       0.0090 |   0.1157 |  0.0951
     9 |    0.0130 |   0.0088 |         0.0130 |       0.0088 |   0.1142 |  0.0938
    10 |    0.0133 |   0.0091 |         0.0133 |       0.0091 |   0.1152 |  0.0956
    11 |    0.0128 |   0.0087 |         0.0128 |       0.0087 |   0.1130 |  0.0931
    12 |    0.0127 |   0.0086 |         0.0127 |       0.0086 |   0.1128 |  0.0929
    13 |    0.0123 |   0.0082 |         0.0123 |       0.0082 |   0.1111 |  0.0907
    14 |    0.0122 |   0.0081 |         0.0122 |       0.0081 |   0.1105 |  0.0899
    15 |    0.0120 |   0.0079 |         0.0120 |       0.0079 |   0.1096 |  0.0890
    16 |    0.0120 |   0.0079 |         0.0119 |       0.0079 |   0.1093 |  0.0887
    17 |    0.0119 |   0.0080 |         0.0119 |       0.0079 |   0.1092 |  0.0892
    18 |    0.0120 |   0.0081 |         0.0120 |       0.0081 |   0.1094 |  0.0897
    19 |    0.0121 |   0.0084 |         0.0121 |       0.0083 |   0.1099 |  0.0911
    20 |    0.0122 |   0.0086 |         0.0122 |       0.0085 |   0.1103 |  0.0922

The degree that minimizes the error on the test set is 4 with an MSE of 0.0077.

```


