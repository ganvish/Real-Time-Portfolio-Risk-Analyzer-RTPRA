import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, model, learning_rate=1e-3, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    def train(self, train_data: np.ndarray, epochs: int = 50, batch_size: int = 32, val_data: np.ndarray = None):
        """
        Train the autoencoder.
        train_data shape: (num_samples, seq_len, num_features)
        """
        # Create DataLoader
        train_tensor = torch.FloatTensor(train_data).to(self.device)
        dataset = TensorDataset(train_tensor, train_tensor) # Autoencoder: input == target
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if val_data is not None:
            val_tensor = torch.FloatTensor(val_data).to(self.device)
            val_dataset = TensorDataset(val_tensor, val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)

        history = {'train_loss': [], 'val_loss': []}

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            
            for batch_x, batch_y in loader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item() * batch_x.size(0)
            
            train_loss /= len(loader.dataset)
            history['train_loss'].append(train_loss)
            
            val_loss_str = ""
            if val_loader:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        outputs = self.model(batch_x)
                        loss = self.criterion(outputs, batch_y)
                        val_loss += loss.item() * batch_x.size(0)
                val_loss /= len(val_loader.dataset)
                history['val_loss'].append(val_loss)
                val_loss_str = f", Val Loss: {val_loss:.4f}"
            
            if (epoch + 1) % 5 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.4f}{val_loss_str}")

        return history
        
    def predict(self, data: np.ndarray):
        self.model.eval()
        tensor = torch.FloatTensor(data).to(self.device)
        with torch.no_grad():
            reconstructed = self.model(tensor)
        return reconstructed.cpu().numpy()
        
    def get_reconstruction_error(self, data: np.ndarray):
        """Calculate MSE per sample"""
        reconstructed = self.predict(data)
        mse = np.mean(np.square(data - reconstructed), axis=(1, 2))
        return mse
