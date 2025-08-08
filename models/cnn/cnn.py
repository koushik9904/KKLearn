import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import Adam, SGD, RMSprop
from torchvision import transforms

class CNN(nn.Module):
    def __init__(self, task='classification'):
        super(CNN, self).__init__()

        self.task = task
        # Define convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)

        # Define batch normalization layers
        self.bn1 = nn.BatchNorm2d(128)
        self.bn2 = nn.BatchNorm2d(256)

        # Define pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Calculate the output size after convolutions and pooling
        self.flattened_size = self._get_flattened_size()

        # Fully connected layers with calculated flattened size
        self.fc1 = nn.Linear(self.flattened_size, 1024)
        self.fc2 = nn.Linear(1024, 256)

        if self.task == 'classification':
            self.output_layer = nn.Linear(256, 4)  # For 4-class classification
        elif self.task == 'regression':
            self.output_layer = nn.Linear(256, 1)  # For regression

    def _get_flattened_size(self):
        # Calculate output size dynamically
        sample_input = torch.randn(1, 1, 28, 28)
        x = self.pool(F.relu(self.bn1(self.conv1(sample_input))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        return x.numel()  # Get the flattened size dynamically

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        x = x.view(x.size(0), -1)  # Flatten for fully connected layer
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        if self.task == 'classification':
            x = self.output_layer(x)  # Classification output
        elif self.task == 'regression':
            x = self.output_layer(x)  # Regression output

        return x