import pandas as pd
import numpy as np
from tqdm import tqdm
import wandb
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler, MultiLabelBinarizer, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, hamming_loss
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from performance_measures.classification_metrics import ClassificationMetrics
from models.MLP.MLP import MLP, MLP_MultiLabel
from models.AutoEncoders.AutoEncoder import AutoEncoder
from models.knn.knn import knn_best


file_path = "../../data/external/WineQT.csv"

df = pd.read_csv(file_path)

description = df.describe()
print(description)

df.hist(bins=15, figsize=(15, 10), layout=(4, 4), color='orange')

plt.tight_layout()
plt.show()


features = df.drop(['quality', 'Id'], axis=1)
imputer = SimpleImputer(strategy='mean')
imputed_data = imputer.fit_transform(features)

standard_scaler = StandardScaler()
standardised_data = standard_scaler.fit_transform(imputed_data)
minmax_scalar = MinMaxScaler()
gaussian_normalized_data = minmax_scalar.fit_transform(standardised_data)
# gaussian_normalized_data = standard_scaler.fit_transform(imputed_data)
gaussian_normalized_df = pd.DataFrame(gaussian_normalized_data, columns=features.columns)


gaussian_normalized_df['quality'] = df['quality']  # Add 'quality' back to the dataframe
gaussian_normalized_df.to_csv('../../data/interim/3/gaussian_normalized_data.csv', index=False)

# print("Gaussian Normalized Data (with mean imputation for missing values):")
# print(gaussian_normalized_df.head())







gaussian_normalized_df = pd.read_csv('../../data/interim/3/gaussian_normalized_data.csv')



X = gaussian_normalized_df.drop(['quality'], axis=1)
y = df['quality'].values

mlp = MLP(input_size=11, output_size=6, hidden_layers=[20], activation='sigmoid', optimizer='batch', epochs=1000)

# y_encoded = pd.get_dummies(y, prefix='quality', columns=['quality'])
encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y.reshape(-1, 1))
# print(y_encoded)


X_train, X_temp, y_train, y_temp = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
# y_train_encoded = pd.get_dummies(y_train, prefix='quality', columns=['quality'])
mlp.fit(X_train, y_train)
predictions = mlp.predict(X_val)
decoded_predictions = np.argmax(predictions, axis=1)
y_val_decoded = np.argmax(y_val, axis=1)

# mlp.gradient_check(X_train, y_train)
metrics = ClassificationMetrics()
print(metrics.calculate_metrics(y_val_decoded, decoded_predictions))




sweep_configurations = {
    "method": "grid",
    "name": "Hyperparameter Tuning",
    "metric": {
        "goal": "maximize",
        "name": "val_accuracy"
    },
    "parameters": {
        "lr": {
            "values": [0.001, 0.01]
        },
        "hidden_layers": {
            "values": [[7], [20, 5], [20, 15, 30]]
        },
        "optimizer": {
            "values": ["sgd", "batch", "mini-batch"]
        },
        "activation_function": {
            "values": ["sigmoid", "tanh", "relu"]
        },
        "batch_size": {
            "values": [16, 32]
        }
    }
}



def sweep_train(config=None):
    with wandb.init(config=config):
        config = wandb.config

        gaussian_normalized_df = pd.read_csv('../../data/interim/3/gaussian_normalized_data.csv')

        # Example initialization for X_train, y_train, X_val, y_val (replace with actual data)
        X = gaussian_normalized_df.drop(['quality'], axis=1)
        y = gaussian_normalized_df['quality'].values

        # y_encoded = pd.get_dummies(y, prefix='quality', columns=['quality'])
        encoder = OneHotEncoder(sparse_output=False)
        y_encoded = encoder.fit_transform(y.reshape(-1, 1))
        # print(y_encoded)


        X_train, X_temp, y_train, y_temp = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        model = MLP(input_size=X_train.shape[1], output_size=6, hidden_layers=config.hidden_layers, 
                    learning_rate=config.lr, optimizer=config.optimizer,
                    activation=config.activation_function, batch_size=config.batch_size)
        history = model.fit(X_train, y_train, X_val, y_val)


        val_accuracy = history['val_accuracy'][-1]
        # wandb.log({'val_accuracy': val_accuracy})

        # Save the best model if it has the best validation accuracy so far
        global best_val_accuracy
        global best_model_params

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_params = {
                'lr': config.lr,
                'hidden_layers': config.hidden_layers,
                'optimizer': config.optimizer,
                'activation_function': config.activation_function,
                'batch_size': config.batch_size,
                'val_accuracy': val_accuracy
            }

            # Save the best model parameters to a JSON file
            model.save_best_model(best_model_params, filepath='best_model.json')

# Initialize the global variables to track the best model
best_val_accuracy = 0.0
best_model_params = None

sweep_id = wandb.sweep(sweep_configurations, project="mlp-hyperparameter-tuning")
wandb.agent(sweep_id, function=sweep_train)








print("Evaluating model using best hyperparameters obtained by tuning")
best_mlp = MLP(11, 6, [20, 15, 30], activation='sigmoid', optimizer='mini-batch', learning_rate=0.01, batch_size=16, epochs=100)
best_mlp.fit(X_train, y_train)
predictions = best_mlp.predict(X_test)
decoded_predictions = np.argmax(predictions, axis=1)
y_test_decoded = np.argmax(y_test, axis=1)


# best_mlp.gradient_check(X_train, y_train)
metrics = ClassificationMetrics()
print(metrics.calculate_metrics(y_test_decoded, decoded_predictions))








activations = ['sigmoid', 'tanh', 'relu', 'linear']
losses_by_activation = {}

for activation in activations:
    model = MLP(11, 6, [20, 15, 30], activation=activation, optimizer='mini-batch', learning_rate=0.01, batch_size=16, epochs=100)
    history = model.fit(X_train, y_train)
    losses_by_activation[activation] = history['loss']

# Plotting loss vs epochs for each activation
plt.figure(figsize=(10, 6))
for activation in losses_by_activation:
    plt.plot(range(1, len(losses_by_activation[activation]) + 1), losses_by_activation[activation], label=activation)
plt.title('Loss vs Epochs for Different Activation Functions')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()



learning_rates = [0.001, 0.01, 0.1, 0.5]
losses_by_lr = {}

for lr in learning_rates:
    model = MLP(11, 6, [20, 15, 30], activation='sigmoid', optimizer='mini-batch', learning_rate=lr, batch_size=16, epochs=100)
    history = model.fit(X_train, y_train)
    losses_by_lr[lr] = history['loss']

# Plotting loss vs epochs for each learning rate
plt.figure(figsize=(10, 6))
for lr in losses_by_lr:
    plt.plot(range(1, len(losses_by_lr[lr]) + 1), losses_by_lr[lr], label=f'LR: {lr}')
plt.title('Loss vs Epochs for Different Learning Rates')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()


batch_sizes = [8, 16, 32, 64]
losses_by_batch_size = {}

for batch_size in batch_sizes:
    model = MLP(11, 6, [20, 15, 30], activation='sigmoid', optimizer='mini-batch', learning_rate=0.01, batch_size=batch_size, epochs=100)
    history = model.fit(X_train, y_train)
    losses_by_batch_size[batch_size] = history['loss']

# Plotting loss vs epochs for each batch size
plt.figure(figsize=(10, 6))
for batch_size in losses_by_batch_size:
    plt.plot(range(1, len(losses_by_batch_size[batch_size]) + 1), losses_by_batch_size[batch_size], label=f'Batch Size: {batch_size}')
plt.title('Loss vs Epochs for Different Batch Sizes')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()













df = pd.read_csv("../../data/external/advertisement.csv")

# Replace 'NA' with np.nan for handling
df.replace('NA', np.nan, inplace=True)

# Fill missing numerical values with the mean
numerical_cols = ['age', 'income', 'purchase_amount', 'children']
df[numerical_cols] = df[numerical_cols].astype(float)  # Convert numerical columns to float
df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())  # Fill NA with mean

# Fill missing categorical values with the mode (most frequent value)
categorical_cols = ['gender', 'education', 'city', 'married', 'occupation', 'most bought item']
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)  # Fill NA with mode

# Label Encoding for categorical features
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Storing encoders for future use

# Standardization for numerical columns
scaler = StandardScaler()
scaled_numericals = scaler.fit_transform(df[numerical_cols])

# MultiLabelBinarizer for 'labels' (multi-label target)
mlb = MultiLabelBinarizer()
binary_labels = mlb.fit_transform(df['labels'].str.split())

# Combine processed features
processed_data = pd.concat([pd.DataFrame(scaled_numericals, columns=numerical_cols), 
                            df[categorical_cols].reset_index(drop=True)], axis=1)

# Output the processed data and binary labels

data = pd.concat([processed_data, pd.DataFrame(binary_labels, columns=mlb.classes_)], axis=1)
data.to_csv('../../data/interim/3/advertisement_preprocessed.csv', index=False)

# print("Gaussian Normalized Data (with mean imputation for missing values):")
# print(gaussian_normalized_df.head())


data1 = pd.read_csv('../../data/interim/3/advertisement_preprocessed.csv')

label_columns = list(mlb.classes_)

# Separate feature matrix X and target labels y
X = data1.drop(label_columns, axis=1)
y = data1[label_columns].values  # Convert binary label columns to numpy array
# X = processed_data
# y = binary_labels

print(y.shape)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

mlp_ml = MLP_MultiLabel(input_size=10, output_size=8, hidden_layers=[20, 30, 7], activation='sigmoid')
mlp_ml.fit(X_train, y_train)
predictions = mlp_ml.predict(X_val)
binary_predictions = np.where(predictions > 0.35, 1, 0)

accuracy = accuracy_score(y_val, binary_predictions)
precision = precision_score(y_val, binary_predictions, average='macro', zero_division=1)
recall = recall_score(y_val, binary_predictions, average='macro', zero_division=1)
f1 = f1_score(y_val, binary_predictions, average='macro', zero_division=1)
hamming = hamming_loss(y_val, binary_predictions)

# Print all metrics
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision (macro-averaged): {precision * 100:.2f}%")
print(f"Recall (macro-averaged): {recall * 100:.2f}%")
print(f"F1-Score (macro-averaged): {f1 * 100:.2f}%")
print(f"Hamming Loss: {hamming:.4f}")

def sweep_train_ML(config=None):
    with wandb.init(config=config):
        config = wandb.config

        data1 = pd.read_csv('../../data/interim/3/advertisement_preprocessed.csv')

        label_columns = list(mlb.classes_)

        X = data1.drop(label_columns, axis=1)
        y = data1[label_columns].values

        # print(y.shape)

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        # print(y_encoded)


        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        model = MLP_MultiLabel(input_size=X_train.shape[1], output_size=8, hidden_layers=config.hidden_layers, 
                    learning_rate=config.lr, optimizer=config.optimizer,
                    activation=config.activation_function, batch_size=config.batch_size)
        history = model.fit(X_train, y_train, X_val, y_val)


        val_accuracy = history['val_accuracy'][-1]
        # wandb.log({'val_accuracy': val_accuracy})

        # Save the best model if it has the best validation accuracy so far
        global best_val_accuracy_ML
        global best_model_params_ML

        if val_accuracy > best_val_accuracy_ML:
            best_val_accuracy_ML = val_accuracy
            best_model_params_ML = {
                'lr': config.lr,
                'hidden_layers': config.hidden_layers,
                'optimizer': config.optimizer,
                'activation_function': config.activation_function,
                'batch_size': config.batch_size,
                'val_accuracy': val_accuracy
            }

            # Save the best model parameters to a JSON file
            model.save_best_model(best_model_params_ML, filepath='best_model_multiLabel.json')

best_val_accuracy_ML = 0.0
best_model_params_ML = None


sweep_id = wandb.sweep(sweep_configurations, project="mlpMultiLabel-hyperparameter-tuning")
wandb.agent(sweep_id, function=sweep_train_ML)
# print(y_val)
# # Print feature matrix and labels
# print("Processed Feature Matrix (X):\n", X)
# print("\nMulti-label Binary Target (y):\n", y)































# For Regression

file_path = "../../data/external/HousingData.csv"

df = pd.read_csv(file_path)

description = df.describe()
print(description)

df.hist(bins=15, figsize=(15, 10), layout=(4, 4), color='orange')

plt.tight_layout()
plt.show()


imputer = SimpleImputer(strategy='mean')
imputed_data = imputer.fit_transform(df)

standard_scaler = StandardScaler()
standardised_data = standard_scaler.fit_transform(imputed_data)
minmax_scalar = MinMaxScaler()
gaussian_normalized_data = minmax_scalar.fit_transform(standardised_data)
# gaussian_normalized_data = minmax_scalar.fit_transform(imputed_data)
gaussian_normalized_df = pd.DataFrame(gaussian_normalized_data, columns=df.columns)

# print(gaussian_normalized_df)
gaussian_normalized_df.to_csv('../../data/interim/3/gaussian_normalized_Housingdata.csv', index=False)

# print("Gaussian Normalized Data (with mean imputation for missing values):")
# print(gaussian_normalized_df.head())

gaussian_normalized_df = pd.read_csv('../../data/interim/3/gaussian_normalized_Housingdata.csv')



X = gaussian_normalized_df.drop(['MEDV'], axis=1)
y = gaussian_normalized_df['MEDV'].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
# y_train_encoded = pd.get_dummies(y_train, prefix='quality', columns=['quality'])

# print(X_train.shape)



mlp_regression = MLP(input_size=13, output_size=1, hidden_layers=[20], task_type='regression')

mlp_regression.fit(X_train, y_train)
predictions = mlp_regression.predict(X_val)
# print(predictions)
mlp_regression.gradient_check(X_train, y_train)
print(mlp_regression._cost(predictions, y_train))



sweep_configurations_regression = {
    "method": "grid",
    "name": "Hyperparameter Tuning",
    "metric": {
        "goal": "minimize",
        "name": "val_mse"
    },
    "parameters": {
        "lr": {
            "values": [0.001, 0.01]
        },
        "hidden_layers": {
            "values": [[7], [20, 5], [20, 15, 30]]
        },
        "optimizer": {
            "values": ["sgd", "batch", "mini-batch"]
        },
        "activation_function": {
            "values": ["sigmoid", "tanh", "relu"]
        },
        "batch_size": {
            "values": [16, 32]
        }
    }
}


def sweep_train_Regression(config=None):
    with wandb.init(config=config):
        config = wandb.config

        data1 = pd.read_csv('../../data/interim/3/gaussian_normalized_Housingdata.csv')


        X = data1.drop(['MEDV'], axis=1)
        y = data1['MEDV'].values

        # print(y.shape)

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


        model = MLP(input_size=X_train.shape[1], output_size=1, hidden_layers=config.hidden_layers, 
                    learning_rate=config.lr, optimizer=config.optimizer,
                    activation=config.activation_function, batch_size=config.batch_size, task_type='regression')
        history = model.fit(X_train, y_train, X_val, y_val)


        val_mse = history['val_MSE'][-1]
        # wandb.log({'val_accuracy': val_accuracy})

        # Save the best model if it has the best validation accuracy so far
        global best_val_mse_regression
        global best_model_params_regression

        if val_mse < best_val_mse_regression:
            best_val_mse_regression = val_mse
            best_model_params_regression = {
                'lr': config.lr,
                'hidden_layers': config.hidden_layers,
                'optimizer': config.optimizer,
                'activation_function': config.activation_function,
                'batch_size': config.batch_size,
                'val_mse': val_mse
            }

            # Save the best model parameters to a JSON file
            model.save_best_model(best_model_params_regression, filepath='best_model_regression.json')

best_val_mse_regression = 1e9
best_model_params_regression = None


sweep_id = wandb.sweep(sweep_configurations_regression, project="mlpRegression-hyperparameter-tuning")
wandb.agent(sweep_id, function=sweep_train_Regression)

print("BEST REGRESSION MODEL")
best_regressor_model = MLP(input_size=13, output_size=1, hidden_layers=[20, 15, 30], learning_rate=0.001, task_type='regression')
best_regressor_model.fit(X_train, y_train)
y_pred = best_regressor_model.predict(X_test)
print(best_regressor_model._cost(y_pred, y_test), best_regressor_model._mae(y_pred, y_test))













file_path = "../../data/external/diabetes.csv"

df = pd.read_csv(file_path)


data = df.drop(['Outcome'], axis=1)
imputer = SimpleImputer(strategy='mean')
imputed_data = imputer.fit_transform(data)

standard_scaler = StandardScaler()
standardised_data = standard_scaler.fit_transform(imputed_data)
minmax_scalar = MinMaxScaler()
gaussian_normalized_data = minmax_scalar.fit_transform(standardised_data)
# gaussian_normalized_data = minmax_scalar.fit_transform(imputed_data)
gaussian_normalized_df = pd.DataFrame(gaussian_normalized_data, columns=df.columns[:8])
gaussian_normalized_df['Outcome'] = df['Outcome']
# print(gaussian_normalized_df.shape)
# print(gaussian_normalized_df)
gaussian_normalized_df.to_csv('../../data/interim/3/gaussian_normalized_diabetes.csv', index=False)

# print("Gaussian Normalized Data (with mean imputation for missing values):")
# print(gaussian_normalized_df.head())

gaussian_normalized_df = pd.read_csv('../../data/interim/3/gaussian_normalized_diabetes.csv')

X = gaussian_normalized_df.drop(['Outcome'], axis=1)
y = gaussian_normalized_df['Outcome'].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


model = MLP(input_size=8,output_size=1, hidden_layers=[20], task_type='regression')

mses = []
bces = []

history = model.fit(X_train, y_train)
mses = history['train_MSE']
bces = history['BCE']
epochs = range(1, len(mses) + 1)  # X-axis values (epochs)

# Plot for MSE
plt.figure(figsize=(12, 5))

# Plotting MSE vs Epochs
plt.subplot(1, 2, 1)
plt.plot(epochs, mses, 'b-', label='Train MSE')
plt.title('Mean Squared Error vs Epochs')
plt.xlabel('Epochs')
plt.ylabel('Train MSE')
plt.legend()

# Plotting BCE vs Epochs
plt.subplot(1, 2, 2)
plt.plot(epochs, bces, 'r-', label='Binary Cross-Entropy (BCE)')
plt.title('Binary Cross-Entropy vs Epochs')
plt.xlabel('Epochs')
plt.ylabel('BCE')
plt.legend()

plt.tight_layout()
plt.show()












data = pd.read_csv("../../data/interim/spotify_normalised.csv")

# Separate features and target
X = data.drop(columns=['track_genre'])
y = data['track_genre']

# Encode 'track_genre' using unique indices
unique_genres = y.unique()
genre_to_index = {genre: idx for idx, genre in enumerate(unique_genres)}
y_encoded = y.map(genre_to_index)
# print(y_encoded)

input_size = X.shape[1]  # Number of features in the dataset
latent_size = 7  # Size of the latent representation
hidden_layers_encoder = [10]  # Hidden layers for encoder
hidden_layers_decoder = [10]  # Hidden layers for decoder
# Initialize the autoencoder
autoencoder = AutoEncoder(input_size=input_size, latent_size=latent_size,
                          hidden_layers_encoder=hidden_layers_encoder,
                          hidden_layers_decoder=hidden_layers_decoder,
                          activation='sigmoid', learning_rate=0.01,
                          optimizer='sgd', batch_size=16, epochs=100,
                          early_stopping=True)
autoencoder2 = AutoEncoder(input_size=input_size, latent_size=latent_size,
                          hidden_layers_encoder=hidden_layers_encoder,
                          hidden_layers_decoder=hidden_layers_decoder,
                          activation='sigmoid', learning_rate=0.01,
                          optimizer='sgd', batch_size=16, epochs=100,
                          early_stopping=True)
# Split data for training and validation
X_train, X_temp, y_train, y_temp = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


print(y_train.shape)
# Train the autoencoder
autoencoder.fit(X_train, y_train.values)
autoencoder2.fit(X_val, y_val.values)
# Get the latent representation
latent_representation_train_set = autoencoder.get_latent(X_train)
latent_representation_val_set = autoencoder2.get_latent(X_val)

print("Latent representation shape:", latent_representation_train_set.shape)
print("Latent representation shape:", latent_representation_val_set.shape)

train_df = pd.DataFrame(latent_representation_train_set)
train_df.to_csv("../../data/interim/3/reduced_AutoEncoder.csv")
val_df = pd.DataFrame(latent_representation_val_set)
val_df.to_csv("../../data/interim/3/reduced_AutoEncoder_val.csv")


model_knn = knn_best(16)
model_knn.fit(latent_representation_train_set, y_train)
predictions = model_knn.predict(latent_representation_val_set)

metrics = ClassificationMetrics()
print(metrics.calculate_metrics(y_val, predictions))
one_hot_encoder = OneHotEncoder(sparse_output=False)

# Fit and transform the y values
y_train_one_hot = one_hot_encoder.fit_transform(y_train.values.reshape(-1, 1))
y_val_one_hot = one_hot_encoder.transform(y_val.values.reshape(-1, 1))

model_mlp = MLP(input_size=7, output_size=114, hidden_layers=[20, 30, 7])

model_mlp.fit(latent_representation_train_set, y_train_one_hot)
predictions = model_mlp.predict(latent_representation_val_set)

print(f"accuracy:{accuracy_score(y_val_one_hot, predictions)}, precision:{precision_score(y_val_one_hot, predictions,average='macro',zero_division=1)}")
print(f"recall:{recall_score(y_val_one_hot, predictions,average='macro',zero_division=1)}, f1-score:{f1_score(y_val_one_hot, predictions,average='macro',zero_division=1)}")