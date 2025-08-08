import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from performance_measures.classification_metrics import ClassificationMetrics
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.knn.knn import knn_best


def get_distinct_genres(input_file):
    df = pd.read_csv(input_file)
    genres = df['track_genre'].unique().tolist()
    return genres

def normalize_data(df, numerical_variables_idx, means=None, stds=None):
    numerical_df = df.iloc[:, numerical_variables_idx]
    
    if means is None or stds is None:
        means = numerical_df.mean()
        stds = numerical_df.std()

    df.iloc[:, numerical_variables_idx] = (numerical_df - means) / stds
    return df, means, stds

def split_data_by_genre_2(train_file, val_file, test_file, numerical_variables_idx):

    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)
    test_df = pd.read_csv(test_file)

    genres = get_distinct_genres(train_file)
    genre_dict = {genre: idx for idx, genre in enumerate(genres)}

    train_df, means, stds = normalize_data(train_df, numerical_variables_idx)
    val_df, _, _ = normalize_data(val_df, numerical_variables_idx, means, stds)
    test_df, _, _ = normalize_data(test_df, numerical_variables_idx, means, stds)

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []

    grouped_train = train_df.groupby('track_genre')
    grouped_val = val_df.groupby('track_genre')
    grouped_test = test_df.groupby('track_genre')

    for genre in genres:
        if genre in grouped_train.groups:
            train_group = grouped_train.get_group(genre)
            X_train.extend(train_group.iloc[:, numerical_variables_idx].values.tolist())
            y_train.extend([genre_dict[genre]] * len(train_group))
        
        if genre in grouped_val.groups:
            val_group = grouped_val.get_group(genre)
            X_val.extend(val_group.iloc[:, numerical_variables_idx].values.tolist())
            y_val.extend([genre_dict[genre]] * len(val_group))
        
        if genre in grouped_test.groups:
            test_group = grouped_test.get_group(genre)
            X_test.extend(test_group.iloc[:, numerical_variables_idx].values.tolist())
            y_test.extend([genre_dict[genre]] * len(test_group))
    
    return X_train, X_val, X_test, y_train, y_val, y_test
