import numpy as np
import pandas as pd
from tqdm import tqdm
import wandb
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, hamming_loss, r2_score
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from performance_measures.classification_metrics import ClassificationMetrics

class MLP:
    def __init__(self, input_size, output_size, hidden_layers=[3], activation='sigmoid', learning_rate=0.01, optimizer='sgd', batch_size=16, epochs=100, early_stopping=False, task_type='classification', flag=1):
        # Hyperparameters
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        self.activation_func = activation
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping = early_stopping
        self.task_type = task_type
        self.flag = flag
        # self.best_model = None

        # Initialize weights
        self.weights, self.biases = self.initialize_weights()


    def initialize_weights(self):
        layers = [self.input_size] + self.hidden_layers + [self.output_size]
        # print(layers)
        weights = []
        biases = []
        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i + 1])
            b = np.zeros((1, layers[i + 1]))  # Bias for the next layer
            # print(i, b.shape)
            weights.append(w)
            biases.append(b)

        # print(weights)
        return weights, biases

    def activation(self, z, deriv=False):
        if self.activation_func == 'sigmoid':
            if deriv:
                return self.sigmoid_prime(z)
            return self.sigmoid(z)
        elif self.activation_func == 'tanh':
            if deriv:
                return self.tanh_prime(z)
            return self.tanh(z)
        elif self.activation_func == 'relu':
            if deriv:
                return self.relu_prime(z)
            return self.relu(z)
        elif self.activation_func == 'linear':
            if deriv:
                return 1
            return z

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def sigmoid_prime(self, z):
        return self.sigmoid(z) * (1 - self.sigmoid(z))

    def tanh(self, z):
        return np.tanh(z)

    def tanh_prime(self, z):
        return 1 - np.tanh(z)**2

    def relu(self, z):
        return np.maximum(0, z)

    def relu_prime(self, z):
        return np.where(z > 0, 1, 0)

    def linear(self, z):
        return z
    
    def linear_prime(self, z):
        return np.ones_like(z)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True)) 
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)  

    def forward(self, X):
        self.a = [X] 
        self.z = []
        # Loop through all but the last layer
        for i in range(len(self.weights) - 1):
            z = np.dot(self.a[-1], self.weights[i]) + self.biases[i]
            self.z.append(z)
            a = self.activation(z)  # Apply chosen activation (Sigmoid, ReLU, etc.)
            self.a.append(a)
        
        # For the final layer, apply softmax activation
        if self.task_type == 'classification':
            z = np.dot(self.a[-1], self.weights[-1]) + self.biases[-1]
            self.z.append(z)
            a = self.softmax(z)  # Apply softmax to the output layer
            self.a.append(a)
        elif self.task_type == 'regression':
            z = np.dot(self.a[-1], self.weights[-1]) + self.biases[-1]
            self.z.append(z)
            a = self.activation(z)  # Apply chosen activation (Sigmoid, ReLU, etc.)
            self.a.append(a)
        else:
            print("-----------------------Mention a valid method------------------------")
        
        return self.a[-1]

    def backpropagation(self, X, y):
        # Forward pass
        # print(X.shape)

        y_pred = self.forward(X)
        
        # Compute the delta for the output layer
        if self.task_type == 'classification':
            # print(y_pred.shape, y.shape)
            delta = (y_pred - y)
        elif self.task_type == 'regression':
            delta = (y_pred - y.reshape(-1, 1))/y.shape[0]
            # print(y_pred.shape)
        # Backpropagate the gradient
        deltas = [delta]
        for i in range(len(self.weights) - 1, 0, -1):
            # print(i)
            delta = np.dot(deltas[-1], self.weights[i].T) * self.activation(self.z[i-1], deriv=True)
            deltas.append(delta)

        deltas.reverse()

        # Compute gradients for weights and biases
        dW = []
        dB = []
        for i in range(len(self.weights)):
            dW.append(np.dot(self.a[i].T, deltas[i]) / X.shape[0])
            dB.append(np.sum(deltas[i], axis=0, keepdims=True) / X.shape[0])

        return dW, dB

    def update_weights(self, dW, dB):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * dB[i]


    def fit(self, X, y, X_val=None, y_val=None):
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
        history_regression = {'train_MSE':[], 'train_RMSE':[], 'train_R-squared':[], 'val_MSE':[], 'val_RMSE':[], 'val_R-squared':[], 'BCE':[]}
        for epoch in tqdm(range(self.epochs)):
            val_loss, val_accuracy, train_loss, train_accuracy = None, None, None, None
            train_mse, train_rmse, train_r_squared, val_mse, val_rmse, val_r_squared = None, None, None, None, None, None
            if self.optimizer == 'sgd':
                for i in range(0, X.shape[0], self.batch_size):
                    dW, dB = self.backpropagation(X[i:i + 1], y[i:i + 1])
                    self.update_weights(dW, dB)
            elif self.optimizer == 'batch':
                dW, dB = self.backpropagation(X, y)
                self.update_weights(dW, dB)
            elif self.optimizer == 'mini-batch':
                for i in range(0, X.shape[0], self.batch_size):
                    dW, dB = self.backpropagation(X[i:i + self.batch_size], y[i:i + self.batch_size])
                    self.update_weights(dW, dB)

            
            if self.task_type == 'classification' and self.flag == 1:
                train_loss = self._cost(self.forward(X), y)
                metrics = ClassificationMetrics()
                pred_y = self.predict(X)
                train_accuracy = metrics.accuracy(np.argmax(y, axis=1), np.argmax(pred_y, axis=1))
                train_metrics = metrics.calculate_metrics(np.argmax(y, axis=1), np.argmax(pred_y, axis=1))


                if X_val is not None and y_val is not None:
                    val_loss = self._cost(self.forward(X_val), y_val)
                    metrics = ClassificationMetrics()
                    pred_y = self.predict(X_val)
                    val_accuracy = metrics.accuracy(np.argmax(y_val, axis=1), np.argmax(pred_y, axis=1))
                    val_metrics = metrics.calculate_metrics(np.argmax(y_val, axis=1), np.argmax(pred_y, axis=1))


                    # Logging metrics to W&B
                    wandb.log({"epoch": epoch+1, 
                            "train_loss": train_loss, 
                            "train_accuracy": train_accuracy,
                            "val_loss": val_loss, 
                            "val_accuracy": val_accuracy,
                            #    "train_precision": train_metrics['precision'],
                            #    "train_recall":  train_metrics['recall'],
                            #    "train_f1_macro": train_metrics['f1_score(macro)'],
                            #    "train_f1_micro": train_metrics['f1_score(micro)'],
                            "val_precision": val_metrics['precision'],
                            "val_recall":  val_metrics['recall'],
                            "val_f1_macro": val_metrics['f1_score(macro)']
                            })
                history['loss'].append(train_loss)
                history['accuracy'].append(train_accuracy)
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_accuracy)
            elif self.task_type == 'regression' and self.flag == 1:
                y_pred = self.forward(X)
                train_mse = self._cost(y_pred=y_pred, y_true=y)
                train_rmse = np.sqrt(train_mse)
                train_r_squared = r2_score(y_pred, y)
                bce = self.BCE(y_pred, y)
                if X_val is not None and y_val is not None:
                    y_pred = self.forward(X_val)
                    val_mse = self._cost(y_pred=y_pred, y_true=y_val)
                    val_rmse = np.sqrt(train_mse)
                    val_r_squared = r2_score(y_pred, y_val)
                    # Logging metrics to W&B
                    wandb.log({"epoch": epoch+1, 
                            "train_mse": train_mse, 
                            "train_rmse": train_rmse,
                            "train_r_squared": train_r_squared, 
                            "val_mse": val_mse,
                            "val_rmse":  val_rmse,
                            "val_r_squared": val_r_squared
                            })
                
                history_regression['train_MSE'].append(train_mse)
                history_regression['train_RMSE'].append(train_mse)
                history_regression['train_R-squared'].append(train_r_squared)
                history_regression['val_MSE'].append(val_mse)
                history_regression['val_RMSE'].append(val_rmse)
                history_regression['val_R-squared'].append(val_r_squared)
                history_regression['BCE'].append(bce)
        
            if self.early_stopping and X_val is not None:
                pass
        
        if self.task_type == 'classification' and self.flag == 1:
            return history
        elif self.task_type == 'regression' and self.flag == 1:
            return history_regression
        else:
            print("-----------------------Mention a valid method------------------------")
            return None

    def predict(self, X):
        return self.forward(X)

    def save_best_model(self, best_model_params, filepath='best_model.json'):
        # Saving the best model's hyperparameters and validation accuracy to a JSON file
        with open(filepath, 'w') as f:
            json.dump(best_model_params, f, indent=4)
        print(f"Best model saved to {filepath}")


    def _cost(self, y_pred, y_true):
        m = y_true.shape[0]
        # Clip to prevent division by zero
        if self.task_type == 'classification':
            y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
            loss = -np.sum(y_true * np.log(y_pred)) / m
            return loss
        elif self.task_type == 'regression':
            y_true.reshape(-1, 1)
            return np.mean((y_pred - y_true) ** 2)
        else:
            print("-----------------------Mention a valid method------------------------")

    def BCE(self, y_pred, y_true):
        m = y_true.shape[0]
        # Clip to prevent division by zero
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        loss = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        return loss

    def _mae(self, y_pred, y_true):
        """
        Calculate the Mean Absolute Error (MAE)
        """
        return np.mean(np.abs(y_pred - y_true))
    
    def gradient_check(self, X, y, epsilon=1e-7):
        dW, dB = self.backpropagation(X, y)
        # Numerical gradients calculation
        num_dW = [np.zeros_like(w) for w in self.weights]
        num_dB = [np.zeros_like(b) for b in self.biases]

        for i in range(len(self.weights)):
            for j in range(self.weights[i].shape[0]):
                for k in range(self.weights[i].shape[1]):
                    # Perturb weight by epsilon
                    self.weights[i][j, k] += epsilon
                    loss1 = self._cost(self.forward(X), y)

                    self.weights[i][j, k] -= 2 * epsilon
                    loss2 = self._cost(self.forward(X), y)

                    # Numerical gradient
                    num_dW[i][j, k] = (loss1 - loss2) / (2 * epsilon)

                    # Reset weight
                    self.weights[i][j, k] += epsilon

            # Similarly for biases
            for j in range(self.biases[i].shape[1]):
                self.biases[i][0, j] += epsilon
                loss1 = self._cost(self.forward(X), y)

                self.biases[i][0, j] -= 2 * epsilon
                loss2 = self._cost(self.forward(X), y)

                num_dB[i][0, j] = (loss1 - loss2) / (2 * epsilon)

                self.biases[i][0, j] += epsilon

        # Compare gradients
        for i in range(len(dW)):
            print(f"Layer {i+1} dW difference:", np.allclose(dW[i], num_dW[i], atol=1e-2))
            print(f"Layer {i+1} dB difference:", np.allclose(dB[i], num_dB[i], atol=1e-2))

    






















class MLP_MultiLabel:
    def __init__(self, input_size, output_size, hidden_layers=[3], activation='sigmoid', learning_rate=0.01, optimizer='sgd', batch_size=16, epochs=100, early_stopping=False):
        # Hyperparameters
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        self.activation_func = activation
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping = early_stopping
        # self.best_model = None

        # Initialize weights
        self.weights, self.biases = self.initialize_weights()


    def initialize_weights(self):
        layers = [self.input_size] + self.hidden_layers + [self.output_size]
        # print(layers)
        weights = []
        biases = []
        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i + 1])
            b = np.zeros((1, layers[i + 1]))  # Bias for the next layer
            weights.append(w)
            biases.append(b)

        # print(weights)
        return weights, biases

    def activation(self, z, deriv=False):
        if self.activation_func == 'sigmoid':
            if deriv:
                return self.sigmoid_prime(z)
            return self.sigmoid(z)
        elif self.activation_func == 'tanh':
            if deriv:
                return self.tanh_prime(z)
            return self.tanh(z)
        elif self.activation_func == 'relu':
            if deriv:
                return self.relu_prime(z)
            return self.relu(z)
        elif self.activation_func == 'linear':
            if deriv:
                return 1
            return z

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def sigmoid_prime(self, z):
        z = np.clip(z, -500, 500)
        return self.sigmoid(z) * (1 - self.sigmoid(z))

    def tanh(self, z):
        return np.tanh(z)

    def tanh_prime(self, z):
        return 1 - np.tanh(z)**2

    def relu(self, z):
        return np.maximum(0, z)

    def relu_prime(self, z):
        return np.where(z > 0, 1, 0)

    def linear(self, z):
        return z
    
    def linear_prime(self, z):
        return np.ones_like(z)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True)) 
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)  

    def forward(self, X):

        self.a = [X] 
        self.z = []
        # Loop through all but the last layer
        for i in range(len(self.weights) - 1):
            z = np.dot(self.a[-1], self.weights[i]) + self.biases[i]
            self.z.append(z)
            a = self.activation(z)  # Apply chosen activation (Sigmoid, ReLU, etc.)
            self.a.append(a)
        
        # For the final layer, apply softmax activation
        z = np.dot(self.a[-1], self.weights[-1]) + self.biases[-1]
        self.z.append(z)
        a = self.sigmoid(z)  # Apply sigmoid to the output layer
        self.a.append(a)
        
        return self.a[-1]

    def backpropagation(self, X, y):
        # Forward pass
        y_pred = self.forward(X)
        
        # Compute the delta for the output layer
        delta = (y_pred - y)  # Output layer error, no activation derivative for softmax
        
        # Backpropagate the gradient
        deltas = [delta]
        for i in range(len(self.weights) - 1, 0, -1):
            delta = np.dot(deltas[-1], self.weights[i].T) * self.activation(self.z[i-1], deriv=True)
            deltas.append(delta)

        deltas.reverse()

        # Compute gradients for weights and biases
        dW = []
        dB = []
        for i in range(len(self.weights)):
            dW.append(np.dot(self.a[i].T, deltas[i]) / X.shape[0])
            dB.append(np.sum(deltas[i], axis=0, keepdims=True) / X.shape[0])

        return dW, dB

    def update_weights(self, dW, dB):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * dB[i]


    def fit(self, X, y, X_val=None, y_val=None):
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
        # best_val_acc = float('inf')
        for epoch in tqdm(range(self.epochs)):
            val_loss, val_accuracy = None, None
            train_loss, train_accuracy = None, None
            if self.optimizer == 'sgd':
                for i in range(0, X.shape[0], self.batch_size):
                    dW, dB = self.backpropagation(X[i:i + 1], y[i:i + 1])
                    self.update_weights(dW, dB)
            elif self.optimizer == 'batch':
                dW, dB = self.backpropagation(X, y)
                self.update_weights(dW, dB)
            elif self.optimizer == 'mini-batch':
                for i in range(0, X.shape[0], self.batch_size):
                    dW, dB = self.backpropagation(X[i:i + self.batch_size], y[i:i + self.batch_size])
                    self.update_weights(dW, dB)

                train_loss = self._cost(self.forward(X), y)
                metrics = ClassificationMetrics()
                pred_y = self.predict(X)
                # train_accuracy = metrics.accuracy(np.argmax(y, axis=1), np.argmax(pred_y, axis=1))
                # train_metrics = metrics.calculate_metrics(np.argmax(y, axis=1), np.argmax(pred_y, axis=1))
                train_accuracy = accuracy_score(y, np.where(pred_y > 0.35, 1, 0))
                train_precision = precision_score(y, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)
                train_recall = recall_score(y, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)
                train_f1_score = f1_score(y, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)


            if X_val is not None and y_val is not None:
                val_loss = self._cost(self.forward(X_val), y_val)
                # metrics = ClassificationMetrics()
                pred_y = self.predict(X_val)
                val_accuracy = accuracy_score(y_val, np.where(pred_y > 0.35, 1, 0))
                val_precision = precision_score(y_val, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)
                val_recall = recall_score(y_val, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)
                val_f1_score = f1_score(y_val, np.where(pred_y > 0.35, 1, 0), average='macro', zero_division=1)

                # Logging metrics to W&B
                wandb.log({"epoch": epoch+1, 
                           "train_loss": train_loss, 
                           "train_accuracy": train_accuracy,
                           "val_loss": val_loss, 
                           "val_accuracy": val_accuracy,
                        #    "train_precision": train_metrics['precision'],
                        #    "train_recall":  train_metrics['recall'],
                        #    "train_f1_macro": train_metrics['f1_score(macro)'],
                        #    "train_f1_micro": train_metrics['f1_score(micro)'],
                           "val_precision": val_precision,
                           "val_recall":  val_recall,
                           "val_f1_macro": val_f1_score
                           })
            history['loss'].append(train_loss)
            history['accuracy'].append(train_accuracy)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)
        
            if self.early_stopping and X_val is not None:
                    # Add early stopping logic
                pass
        

        return history

    def predict(self, X):
        return self.forward(X)

    def save_best_model(self, best_model_params, filepath='best_model_multiLabel.json'):
        # Saving the best model's hyperparameters and validation accuracy to a JSON file
        with open(filepath, 'w') as f:
            json.dump(best_model_params, f, indent=4)
        print(f"Best model saved to {filepath}")


    def _cost(self, y_pred, y_true):
        m = y_true.shape[0]
        # Clip to prevent division by zero
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        loss = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        return loss



    def gradient_check(self, X, y, epsilon=1e-7):
        dW, dB = self.backpropagation(X, y)

        # Numerical gradients calculation
        num_dW = [np.zeros_like(w) for w in self.weights]
        num_dB = [np.zeros_like(b) for b in self.biases]

        for i in range(len(self.weights)):
            for j in range(self.weights[i].shape[0]):
                for k in range(self.weights[i].shape[1]):
                    # Perturb weight by epsilon
                    self.weights[i][j, k] += epsilon
                    loss1 = self._cost(self.forward(X), y)

                    self.weights[i][j, k] -= 2 * epsilon
                    loss2 = self._cost(self.forward(X), y)

                    # Numerical gradient
                    num_dW[i][j, k] = (loss1 - loss2) / (2 * epsilon)

                    # Reset weight
                    self.weights[i][j, k] += epsilon

            # Similarly for biases
            for j in range(self.biases[i].shape[1]):
                self.biases[i][0, j] += epsilon
                loss1 = self._cost(self.forward(X), y)

                self.biases[i][0, j] -= 2 * epsilon
                loss2 = self._cost(self.forward(X), y)

                num_dB[i][0, j] = (loss1 - loss2) / (2 * epsilon)

                self.biases[i][0, j] += epsilon

        # Compare gradients
        for i in range(len(dW)):
            print(f"Layer {i+1} dW difference:", np.allclose(dW[i], num_dW[i], atol=epsilon))
            print(f"Layer {i+1} dB difference:", np.allclose(dB[i], num_dB[i], atol=epsilon))

 


