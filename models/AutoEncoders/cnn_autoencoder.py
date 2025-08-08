import torch
import torch.nn as nn

class CnnAutoencoder(nn.Module):
        def __init__(self, num_filters=[16, 32], kernel_size=[3, 3, 6], latent_dim=10):
            super(CnnAutoencoder, self).__init__()

            # Encoder setup
            encoder_layers = []
            in_channels = 1
            idx = 0
            for nf in num_filters:
                encoder_layers.append(nn.Conv2d(in_channels, nf, kernel_size=kernel_size[idx], stride=2, padding=kernel_size[idx] // 2))
                encoder_layers.append(nn.ReLU())
                in_channels = nf
                idx = idx + 1
            self.encoder = nn.Sequential(*encoder_layers)

            self.flatten = nn.Flatten()
        
            # Linear layer to reduce to latent_dim
            self.encoder_fc = nn.Linear(in_features=num_filters[-1] * 7 * 7, out_features=latent_dim)  # Adjust input dim if needed

            # Decoder setup with dynamic layer addition
            decoder_layers = []
            idx = idx - 1
            for nf in reversed(num_filters[:-1]):
                decoder_layers.append(nn.ConvTranspose2d(
                    in_channels, nf, kernel_size=kernel_size[idx], stride=2, padding=kernel_size[idx] // 2, output_padding=1
                ))
                decoder_layers.append(nn.ReLU())
                in_channels = nf
                idx = idx - 1

            # Final layer to exactly match original image size (28x28)
            decoder_layers.append(nn.ConvTranspose2d(
                in_channels, 1, kernel_size=kernel_size[idx], stride=2, padding=kernel_size[idx] // 2, output_padding=1
            ))
            decoder_layers.append(nn.Sigmoid())
            self.decoder = nn.Sequential(*decoder_layers)

        def encode(self, x):
            x = self.encoder(x)
            x = self.flatten(x)  # Flatten to prepare for the fully connected layer
            x = self.encoder_fc(x)  # Linear layer to get the latent representation
            return x
            # return self.encoder(x)

        def decode(self, x):
            x = self.decoder(x.view(x.size(0), -1, 1, 1))
            return x
            # return self.decoder(x)

        def forward(self, x):
            return self.decode(self.encode(x))