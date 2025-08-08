import numpy as np
import pandas as pd


input_file = "../../data/external/spotify.csv"
numerical_variables_idx = []
X_train, X_val, X_test = [], [], []
y_train, y_val, y_test = [], [], []


def get_distinct_genres():
    df = pd.read_csv(input_file)
    genres = df['track_genre'].unique().tolist()
    return genres

def split_data_by_genre(input_file, numerical_variables_idx):
    df = pd.read_csv(input_file)
    genres = get_distinct_genres()
    genre_dict = {genre: idx for idx, genre in enumerate(genres)}
    print(len(genres))
    
    genre_column_idx = df.columns.get_loc('track_genre')


    # Calculate mean and standard deviation for each numerical feature
    numerical_df = df.iloc[:, numerical_variables_idx]
    means = numerical_df.mean()
    stds = numerical_df.std()

    df.iloc[:, numerical_variables_idx] = (numerical_df - means) / stds
    normalized_df = (numerical_df - means) / stds
    df_with_genre = df.iloc[:, numerical_variables_idx + [genre_column_idx]]
    # Save the normalized numerical columns to the output file
    df_with_genre.to_csv("../../data/interim/spotify_normalised.csv", index=False)



    # Group data by 'track_genre'
    grouped = df.groupby('track_genre')

    for genre, group in grouped:
        group = group.sample(frac=1).reset_index(drop=True)  # Shuffle the data
        
        # Split the data into 80% train, 10% validation, and 10% test
        n_total = len(group)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        
        train_data = group.iloc[:n_train]
        test_data = group.iloc[n_train:n_train + n_val]
        val_data = group.iloc[n_train + n_val:]
        
        # Append the data to the respective lists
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
