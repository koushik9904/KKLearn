import csv
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from knn_comparision import plot_inferences, plot_inferences_vs_size
from Task_2 import split_data_by_genre
from second_dataset import split_data_by_genre_2
from Task_2 import get_distinct_genres
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.knn.knn import knn_best
# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).resolve().parents[2]))
from performance_measures.classification_metrics import ClassificationMetrics

input_file = "../../data/external/spotify.csv"
train_file = '../../data/external/spotify-2/train.csv'
val_file = '../../data/external/spotify-2/validate.csv'
test_file = '../../data/external/spotify-2/test.csv'


numerical_variables_idx = []
numerical_variables_list = {}
normalised_numerical_variables_list = {}
popularity_list = []
minimum_values = {}
maximum_values = {}

def save_data_to_csv(X_train, X_val, X_test, y_train, y_val, y_test, folder_path):
    # Create the folder if it doesn't exist
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # Save X datasets
    pd.DataFrame(X_train).to_csv(os.path.join(folder_path, 'X_train.csv'), index=False)
    pd.DataFrame(X_val).to_csv(os.path.join(folder_path, 'X_val.csv'), index=False)
    pd.DataFrame(X_test).to_csv(os.path.join(folder_path, 'X_test.csv'), index=False)

    # Save y datasets
    pd.DataFrame(y_train).to_csv(os.path.join(folder_path, 'y_train.csv'), index=False)
    pd.DataFrame(y_val).to_csv(os.path.join(folder_path, 'y_val.csv'), index=False)
    pd.DataFrame(y_test).to_csv(os.path.join(folder_path, 'y_test.csv'), index=False)


def getData():
    # Open the CSV file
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
                pass
        
        for idx in numerical_variables_idx:
            numerical_variables_list[header[idx]] = []
        
        for idx in numerical_variables_idx:
            value = float(first_row[idx])
            numerical_variables_list[header[idx]].append(value)    # To append values in first row
        for row in reader:
            for idx in numerical_variables_idx:
                value = float(row[idx])
                numerical_variables_list[header[idx]].append(value)      # To append values in remaining rows

def plot_histograms():
    num_features = len(numerical_variables_list)
    num_cols = 3  # Number of columns for subplots
    num_rows = (num_features + num_cols - 1) // num_cols  # Calculate rows needed

    plt.figure(figsize=(15, num_rows * 4))
    
    for i, (feature_name, values) in enumerate(numerical_variables_list.items()):
        plt.subplot(num_rows, num_cols, i + 1)
        plt.hist(values, bins=20, color='skyblue', edgecolor='black')
        plt.title(feature_name)
    
    plt.tight_layout()
    plt.show()

def plot_boxplots():
    num_features = len(numerical_variables_list)
    num_cols = 3
    num_rows = (num_features + num_cols - 1) // num_cols

    plt.figure(figsize=(15, num_rows * 4))
    
    for i, (feature_name, values) in enumerate(numerical_variables_list.items()):
        plt.subplot(num_rows, num_cols, i + 1)
        plt.boxplot(values, vert=True, patch_artist=True)
        plt.title(feature_name)
        # plt.xlabel('Feature')
        # plt.ylabel('Value')
    
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap():
    # Convert the numerical_variables_list to a DataFrame for easier analysis
    df = pd.DataFrame(numerical_variables_list)
    
    # Calculate the correlation matrix
    correlation_matrix = df.corr()
    
    # Plot the heatmap using Seaborn
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Matrix Heatmap')
    plt.show()


def main():
    getData()


    #Task1:plots
    # plot_histograms()
    # plot_boxplots()
    # plot_correlation_heatmap()


    #Task2: knn
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_by_genre(input_file, numerical_variables_idx) 
    save_data_to_csv(X_train, X_val, X_test, y_train, y_val, y_test, "../../data/interim")
    print(f"Training set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    print(f"Test set size: {len(X_test)}")
    


    model = knn_best(k=16)
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    
    metrics_calculator = ClassificationMetrics()
    acc = metrics_calculator.calculate_metrics(y_val, predictions)
    print(acc)



    #plot a bar graph with inference times across various models
    plot_inferences(X_train=X_train, y_train=y_train, X_test=X_val)
    plot_inferences_vs_size(X_train=X_train, y_train=y_train, X_test=X_val)
    


    #Accuracy, precision, recall, f1_score for second dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_by_genre_2(
    train_file, val_file, test_file, numerical_variables_idx
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Test set: {len(X_test)} samples")

    model = knn_best(16, 'manhattan')
    model.fit(X_train=X_train, y=y_train)
    predictions = model.predict(X_test=X_val)

    metrics_calculator = ClassificationMetrics()
    acc = metrics_calculator.calculate_metrics(y_val, predictions)
    print(acc)
    


if __name__ == "__main__":
    main()
