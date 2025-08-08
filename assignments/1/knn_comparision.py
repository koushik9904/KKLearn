import matplotlib.pyplot as plt
import time
from sklearn.neighbors import KNeighborsClassifier
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.knn.knn import knn_best
# Sample data (replace with your actual data)

def measure_inference_time(model, X_test):
    start_time = time.time()
    model.predict(X_test)
    return time.time() - start_time

def measure_inference_time_var_size(model, X_train, y_train, X_test):
    model.fit(X_train, y_train)
    start_time = time.time()
    model.predict(X_test)
    return time.time() - start_time

def plot_inferences(X_train, y_train, X_test):
    initial_knn = knn_best(k=2, distance_metric='euclidean')
    best_knn = knn_best(k=16, distance_metric='manhattan')
    default_knn = KNeighborsClassifier()

    initial_knn.fit(X_train, y_train)
    best_knn.fit(X_train, y_train)
    default_knn.fit(X_train, y_train)

    inference_times = {
        'Initial KNN': measure_inference_time(initial_knn, X_test),
        'Best KNN': measure_inference_time(best_knn, X_test),
        'Default KNN': measure_inference_time(default_knn, X_test)
    }

    models = list(inference_times.keys())
    times = list(inference_times.values())

    plt.figure(figsize=(10, 6))
    plt.bar(models, times, color=['blue', 'green', 'red'])
    plt.xlabel('KNN Models')
    plt.ylabel('Inference Time (seconds)')
    plt.title('Inference Time Comparison for KNN Models')
    plt.show()

def plot_inferences_vs_size(X_train, y_train, X_test):
    train_sizes = [100, 1000, 3000, 5000, 8000, 20000]

    optimized_knn = knn_best(k=11, distance_metric='euclidean')
    best_knn = knn_best(k=16, distance_metric='manhattan')
    # optimized_knn = KNeighborsClassifier(n_neighbors=10)
    default_knn = KNeighborsClassifier()

    inference_times = {
        # 'Initial KNN': [],
        'Best KNN': [],
        'Optimized KNN': [],
        'Default KNN': []
    }

    for size in train_sizes:
        X_train_subset = X_train[:size]
        y_train_subset = y_train[:size]
        
        # inference_times['Initial KNN'].append(measure_inference_time(initial_knn, X_train_subset, y_train_subset, X_test))
        inference_times['Best KNN'].append(measure_inference_time_var_size(best_knn, X_train_subset, y_train_subset, X_test))
        inference_times['Optimized KNN'].append(measure_inference_time_var_size(optimized_knn, X_train_subset, y_train_subset, X_test))
        inference_times['Default KNN'].append(measure_inference_time_var_size(default_knn, X_train_subset, y_train_subset, X_test))

    plt.figure(figsize=(10, 6))

    for model in inference_times:
        plt.plot(train_sizes, inference_times[model], marker='o', label=model)

    plt.xlabel('Training Dataset Size')
    plt.ylabel('Inference Time (seconds)')
    plt.title('Inference Time vs Train Dataset Size for KNN Models')
    plt.legend()
    plt.grid(True)
    plt.show()
