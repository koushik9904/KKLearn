import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
input_file = "../../data/external/spotify.csv"
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.knn.knn import knn_best
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from performance_measures.classification_metrics import ClassificationMetrics
numerical_variables_idx = []


def get_distinct_genres():
    df = pd.read_csv(input_file)
    genres = df['track_genre'].unique().tolist()
    return genres

def split_data_by_genre():
    df = pd.read_csv(input_file)
    genres = get_distinct_genres()
    genre_dict = {genre: idx for idx, genre in enumerate(genres)}
    print(len(genres))

    numerical_df = df.iloc[:, numerical_variables_idx]
    means = numerical_df.mean()
    stds = numerical_df.std()
    
    df.iloc[:, numerical_variables_idx] = (numerical_df - means) / stds

    X_train, X_val, X_test = [], [], []
    y_train, y_val, y_test = [], [], []

    grouped = df.groupby('track_genre')

    for genre, group in grouped:
        group = group.sample(frac=1).reset_index(drop=True)  
        
        n_total = len(group)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        
        train_data = group.iloc[:n_train]
        test_data = group.iloc[n_train:n_train + n_val]
        val_data = group.iloc[n_train + n_val:]
        
        n_total = len(group)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        X_train.extend(train_data.iloc[:, numerical_variables_idx].values.tolist())
        y_train.extend([genre_dict[genre]] * len(train_data))
        
        X_test.extend(test_data.iloc[:, numerical_variables_idx].values.tolist())
        y_test.extend([genre_dict[genre]] * len(val_data))
        
        X_val.extend(val_data.iloc[:, numerical_variables_idx].values.tolist())
        y_val.extend([genre_dict[genre]] * len(test_data))
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def hyperparameter_tuning(X_train, y_train, X_val, y_val):
    k_values = range(1, 20)  
    distance_metrics = ['euclidean', 'manhattan', 'cosine'] 

    best_pairs = []
    
    for k in k_values:
        print(k)
        for metric in distance_metrics:
            print(metric)
            model = knn_best(k=k, distance_metric=metric)
            model.fit(X_train, y_train)
            predictions = model.predict(X_val)
            
            metrics_calculator = ClassificationMetrics()
            accuracy = metrics_calculator.accuracy(y_val, predictions)
            
            best_pairs.append((accuracy, k, metric))
    
    # Sort the list of pairs based on accuracy in descending order
    best_pairs.sort(reverse=True, key=lambda x: x[0])
    
    return best_pairs

def experiment_with_column_dropping(X_train, X_val, X_test, y_train, y_val):
    original_columns = X_train.columns.tolist()
    best_accuracy = 0
    best_columns = original_columns
    
    for col in original_columns:
        cols_to_use = [c for c in original_columns if c != col]
        
        model = knn_best(k=5, distance_metric='euclidean')
        model.fit(X_train[cols_to_use], y_train)
        predictions = model.predict(X_val[cols_to_use])
        
        metrics_calculator = ClassificationMetrics()
        accuracy = metrics_calculator.accuracy(y_val, predictions)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_columns = cols_to_use
    
    print(f"Best accuracy: {best_accuracy:.4f} using columns: {best_columns}")


def main():
    with open(input_file, newline='') as csv_file:
        reader = csv.reader(csv_file)
        
        # Get the header row
        header = next(reader)
        # Get the first row
        first_row = next(reader)

        for idx, val in enumerate(first_row):
            try:
                float(val)

                # store indices with numerical variables
                if idx != 0:
                    numerical_variables_idx.append(idx)         
            except:
                # categorical_variables_idx.append(idx)
                pass

    X_train, X_val, X_test, y_train, y_val, y_test = split_data_by_genre()

    best_pairs = hyperparameter_tuning(X_train, y_train, X_val, y_val)
    
    print("Top 10 {k, distance metric} pairs:")
    for i, (accuracy, k, metric) in enumerate(best_pairs[:10]):
        print(f"Rank {i + 1}: k = {k}, Distance Metric = {metric}, Accuracy = {accuracy:.4f}")

    best_metric = best_pairs[0][2]
    k_values = range(1, 20)
    accuracies = [pair[0] for pair in best_pairs if pair[2] == best_metric]
    
    plt.plot(k_values, accuracies)
    plt.xlabel('k')
    plt.ylabel('Accuracy')
    plt.title(f'k vs Accuracy for {best_metric} distance metric')
    plt.show()

    experiment_with_column_dropping(X_train, X_val, X_test, y_train, y_val)

if __name__ == "__main__":
    main()
