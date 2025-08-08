import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from models.MLP.MLP import MLP
import wandb
import tqdm



# class AutoEncoder:
#     def __init__(self, input_size, encoding_dim, hidden_layers_encoder=[3], hidden_layers_decoder=[3], 
#                  activation='sigmoid', learning_rate=0.01, optimizer='sgd', batch_size=16, epochs=100):

#         # Encoder MLP
#         self.encoder = MLP(input_size, encoding_dim, hidden_layers_encoder, activation, 
#                            learning_rate, optimizer, batch_size, epochs, task_type='regression')
#         # Decoder MLP
#         self.decoder = MLP(encoding_dim, input_size, hidden_layers_decoder, activation, 
#                            learning_rate, optimizer, batch_size, epochs, task_type='regression')

#     def fit(self, X, X_val=None, y_val=None):
#         history = {'loss': [], 'val_loss': []}

#         # Training the autoencoder
#         for epoch in tqdm(range(self.encoder.epochs)):
#             # Forward pass: encode then decode
#             encoded = self.encoder.forward(X)
#             decoded = self.decoder.forward(encoded)
            
#             # Calculate loss for reconstruction
#             loss = self.encoder._cost(decoded, X)
#             history['loss'].append(loss)

#             # Backward pass for decoder
#             dW_decoder, dB_decoder = self.decoder.backpropagation(encoded, X)
#             self.decoder.update_weights(dW_decoder, dB_decoder)

#             # Backward pass for encoder
#             dW_encoder, dB_encoder = self.encoder.backpropagation(X, encoded)
#             self.encoder.update_weights(dW_encoder, dB_encoder)

#             # Validation phase
#             if X_val is not None:
#                 encoded_val = self.encoder.forward(X_val)
#                 decoded_val = self.decoder.forward(encoded_val)
#                 val_loss = self.encoder._cost(decoded_val, X_val)
#                 history['val_loss'].append(val_loss)

#             # Logging to W&B or any other tracking tool
#             wandb.log({"epoch": epoch + 1, "train_loss": loss, "val_loss": val_loss if X_val is not None else None})

#         return history

#     def encode(self, X):
#         """
#         Encode the input data to a lower-dimensional representation.
        
#         Parameters:
#         - X: The input data.
        
#         Returns:
#         - The encoded data.
#         """
#         return self.encoder.forward(X)

#     def decode(self, encoded_data):
#         """
#         Decode the encoded data back to the original dimensionality.
        
#         Parameters:
#         - encoded_data: The lower-dimensional representation.
        
#         Returns:
#         - The reconstructed data.
#         """
#         return self.decoder.forward(encoded_data)

#     def predict(self, X):
#         """
#         Reconstruct the input data by encoding and then decoding it.
        
#         Parameters:
#         - X: The input data.
        
#         Returns:
#         - The reconstructed data.
#         """
#         encoded = self.encode(X)
#         return self.decode(encoded)


class AutoEncoder:
    def __init__(self, input_size, latent_size, hidden_layers_encoder, hidden_layers_decoder, activation='sigmoid', learning_rate=0.01, optimizer='sgd', batch_size=16, epochs=100, early_stopping=False):
        # Encoder
        self.encoder = MLP(input_size=input_size, output_size=latent_size, hidden_layers=hidden_layers_encoder, activation=activation,
                            learning_rate=learning_rate, optimizer=optimizer, batch_size=batch_size, epochs=epochs, early_stopping=early_stopping, task_type='regression', flag=0)
        # Decoder
        self.decoder = MLP(input_size=latent_size, output_size=input_size, hidden_layers=hidden_layers_decoder, activation=activation,
                            learning_rate=learning_rate, optimizer=optimizer, batch_size=batch_size, epochs=epochs, early_stopping=early_stopping, task_type='regression', flag=0)

    def fit(self, X, y, X_val=None):
        # Train the autoencoder (encoder followed by decoder)
        history_encoder = self.encoder.fit(X, y)
        encoded_data = self.encoder.predict(X)
        history_decoder = self.decoder.fit(encoded_data, y)
        return history_encoder, history_decoder

    def get_latent(self, X):
        # Get the reduced representation from the encoder
        latent_representation = self.encoder.forward(X)
        return latent_representation
