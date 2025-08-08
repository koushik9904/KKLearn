import numpy as np
import matplotlib.pyplot as plt
import os
import librosa
import librosa.display
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.KDE.kde import KDE
from models.gmm.gmm import gmm
from hmmlearn import hmm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# Set random seed for reproducibility
np.random.seed(42)

# Parameters for the larger, diffuse circle (3000 points)
outer_circle_points = 3000
outer_circle_radius = 3.0
x_outer = (np.random.rand(outer_circle_points) - 0.5) * 2 * outer_circle_radius
y_outer = (np.random.rand(outer_circle_points) - 0.5) * 2 * outer_circle_radius
outer_mask = np.sqrt(x_outer**2 + y_outer**2) <= outer_circle_radius  # Keep points within the circle
x_outer, y_outer = x_outer[outer_mask], y_outer[outer_mask]

# Parameters for the smaller, dense circle (500 points)
inner_circle_points = 500
inner_circle_radius = 0.5
x_inner = (np.random.rand(inner_circle_points) - 0.5) * 2 * inner_circle_radius
y_inner = (np.random.rand(inner_circle_points) - 0.5) * 2 * inner_circle_radius
inner_mask = np.sqrt(x_inner**2 + y_inner**2) <= inner_circle_radius  # Keep points within the circle
x_inner, y_inner = x_inner[inner_mask] + 1, y_inner[inner_mask] + 1  # Shift the small circle slightly

# Combine the two sets of points
x_data = np.concatenate([x_outer, x_inner])
y_data = np.concatenate([y_outer, y_inner])
data = np.column_stack((x_data, y_data))

# Plot the synthetic data
plt.figure(figsize=(6, 6))
plt.scatter(x_data, y_data, s=1, color="black")
plt.title("Synthetic Data with Overlapping Regions Using Uniform Sampling")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.grid(True)
plt.show()


# Fit KDE model
kde_model = KDE(kernel='gaussian', bandwidth=0.3)
kde_model.fit(data)

# Fit GMM model
gmm_model = gmm(k=2)
gmm_model.fit(data)

gmm_model_1 = gmm(k=3)
gmm_model_1.fit(data)

gmm_model_2 = gmm(k=4)
gmm_model_2.fit(data)

gmm_model_3 = gmm(k=5)
gmm_model_3.fit(data)

# Visualization function
def plot_contours(data, kde_model, gmm_model, resolution=100):
    # Define the grid over which to compute the density
    x_min, y_min = data.min(axis=0) - 1
    x_max, y_max = data.max(axis=0) + 1
    x_grid = np.linspace(x_min, x_max, resolution)
    y_grid = np.linspace(y_min, y_max, resolution)
    X, Y = np.meshgrid(x_grid, y_grid)
    xy_grid = np.vstack([X.ravel(), Y.ravel()]).T

    # KDE density
    kde_density = kde_model.predict(xy_grid).reshape(resolution, resolution)
    
    # GMM density
    gmm_density = np.zeros((resolution, resolution))
    for k in range(gmm_model.k):
        gmm_density += gmm_model.coefficients[k] * gmm_model.gaussian_pdf(xy_grid, gmm_model.mus[k], gmm_model.covariances[k]).reshape(resolution, resolution)

    # Plot KDE density contours
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.contourf(X, Y, kde_density, levels=20, cmap='viridis')
    plt.colorbar(label='Density')
    plt.scatter(data[:, 0], data[:, 1], c='red', s=5, label='Data Points')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('KDE Density Contour')
    plt.legend()

    # Plot GMM density contours
    plt.subplot(1, 2, 2)
    plt.contourf(X, Y, gmm_density, levels=20, cmap='plasma')
    plt.colorbar(label='Density')
    plt.scatter(data[:, 0], data[:, 1], c='blue', s=5, label='Data Points')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('GMM Density Contour')
    plt.legend()

    plt.tight_layout()
    plt.show()

# Plot KDE and GMM density contours
plot_contours(data, kde_model, gmm_model)
plot_contours(data, kde_model, gmm_model_1)
plot_contours(data, kde_model, gmm_model_2)
plot_contours(data, kde_model, gmm_model_3)








# Path to the folder containing .wav files
folder_path = '../../data/external/recordings'

# Function to visualize MFCC for a given .wav file
def visualize_mfcc(file_path):
    # Load the audio file
    y, sr = librosa.load(file_path, sr=None)
    
    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Plot MFCC as a heatmap
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, x_axis='time', sr=sr)
    plt.colorbar(label='MFCC Coefficients')
    plt.yticks(np.arange(mfcc.shape[0]), labels=[f'{i}' for i in range(mfcc.shape[0])])
    plt.title(f'MFCC for {os.path.basename(file_path)}')
    plt.xlabel('Time')
    plt.ylabel('MFCC Coefficient')
    plt.show()

# Visualize MFCC for a sample file
sample_file = os.path.join(folder_path, '0_george_0.wav')  # Change to a specific file in your dataset
visualize_mfcc(sample_file)








# Function to extract MFCC features
def extract_mfcc(file_path, n_mfcc=13, n_fft=512, hop_length=256):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    return mfcc.T  # Transpose to have time steps as rows and features as columns

# Prepare data for each digit
data = {str(digit): [] for digit in range(10)}  # Dictionary to hold MFCC features by digit

for file_name in os.listdir(folder_path):
    if file_name.endswith('.wav'):
        digit = file_name.split('_')[0]  # Extract digit label from filename
        file_path = os.path.join(folder_path, file_name)
        mfcc_features = extract_mfcc(file_path)
        data[digit].append(mfcc_features)

# Train HMMs for each digit
models = {}
n_components = 4  # Number of states in HMM, adjust based on experimentation
for digit, features_list in data.items():
    X = np.concatenate(features_list)  # Combine all MFCC features for this digit
    lengths = [len(features) for features in features_list]  # Track sequence lengths
    model = hmm.GaussianHMM(n_components=n_components, covariance_type="diag", n_iter=100)
    model.fit(X, lengths)
    models[digit] = model

# Function to predict the digit based on test MFCC features
def predict_digit(test_mfcc):
    max_log_prob = float('-inf')
    predicted_digit = None
    for digit, model in models.items():
        log_prob = model.score(test_mfcc)
        if log_prob > max_log_prob:
            max_log_prob = log_prob
            predicted_digit = digit
    return predicted_digit

# Example: Predicting the digit of a new audio sample
test_file = '../../data/external/recordings/7_jackson_40.wav'  # Replace with a sample test file
test_mfcc = extract_mfcc(test_file)

predicted_digit = predict_digit(test_mfcc)
print(f'Predicted digit: {predicted_digit}')













# 1. Data Loading and Preprocessing
data = {str(digit): [] for digit in range(10)}

# Load each .wav file, extract MFCC features, and store them
for filename in os.listdir(folder_path):
    if filename.endswith('.wav'):
        digit = filename.split('_')[0]
        file_path = os.path.join(folder_path, filename)
        
        mfcc_features = extract_mfcc(file_path)
        data[digit].append(mfcc_features)

# Split into train and test sets
train_mfcc = {str(digit): [] for digit in range(10)}
test_mfcc = {str(digit): [] for digit in range(10)}

for digit, features in data.items():
    train, test = train_test_split(features, test_size=0.2, random_state=42)
    train_mfcc[digit].extend(train)
    test_mfcc[digit].extend(test)

# 2. Training HMM Models for Each Digit
models = {}

for digit in range(10):
    digit_mfcc_concat = np.concatenate(train_mfcc[str(digit)])
    lengths = [len(features) for features in train_mfcc[str(digit)]]
    
    # Initialize and train HMM model
    model = hmm.GaussianHMM(n_components=4, covariance_type='diag', n_iter=100)
    model.fit(digit_mfcc_concat, lengths)
    models[digit] = model
    
print("Keys in models dictionary:", models.keys())




print("HMM training complete.")

# 3. Evaluate on Provided Test Set
true_labels = []
predicted_labels = []

for digit in range(10):
    for mfcc_features in test_mfcc[str(digit)]:
        true_labels.append(digit)
        scores = [models[d].score(mfcc_features) for d in range(10)]
        predicted_digit = np.argmax(scores)
        predicted_labels.append(predicted_digit)

# Calculate recognition accuracy for the provided test set
test_accuracy = accuracy_score(true_labels, predicted_labels)
print(f"Recognition accuracy on the provided test set: {test_accuracy * 100:.2f}%")

# 4. Evaluate on Personal Recordings
personal_true_labels = []
personal_predicted_labels = []

personal_recordings_path = '../../data/interim/5/my_recordings'

for digit in range(10):
    personal_digit_path = os.path.join(personal_recordings_path, str(digit))
    if os.path.exists(personal_digit_path):
        for filename in os.listdir(personal_digit_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(personal_digit_path, filename)
                y, sr = librosa.load(file_path, sr=None)
                mfcc_features = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).T
                
                personal_true_labels.append(digit)
                scores = [models[d].score(mfcc_features) for d in range(10)]
                # scores = [models[str(digit)].score(mfcc_features) for digit in range(10)]
                predicted_digit = np.argmax(scores)
                personal_predicted_labels.append(predicted_digit)

                print(f"Filename: {filename}, Actual Digit: {digit}, Predicted Digit: {predicted_digit}")


# Calculate recognition accuracy for personal recordings
personal_accuracy = accuracy_score(personal_true_labels, personal_predicted_labels)
print(f"Recognition accuracy on personal recordings: {personal_accuracy * 100:.2f}%")

# 5. Comparison of Known vs Personal Recordings Performance
print(f"Difference in accuracy (test - personal): {(test_accuracy - personal_accuracy) * 100:.2f}%")















