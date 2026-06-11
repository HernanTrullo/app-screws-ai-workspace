import scipy.io as sio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=5, num_mixtures=5):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.num_mixtures = num_mixtures
        self.output_dim = output_dim

        self.pi = nn.Linear(128, num_mixtures)
        self.mu = nn.Linear(128, num_mixtures * output_dim)
        self.sigma = nn.Linear(128, num_mixtures * output_dim)

    def forward(self, x):
        h = self.hidden(x)
        pi = F.softmax(self.pi(h), dim=1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        return pi, mu, sigma


class MDNTrainer:
    def __init__(self, X=None, Y=None, data_path=None, input_dim=3, output_dim=3, num_mixtures=5, batch_size=256, lr=0.001):
        """
        Inicializa el trainer de MDN.
        
        Parameters:
            X: array de entrada (numpy o torch) - opcional si se proporciona data_path
            Y: array de salida (numpy o torch) - opcional si se proporciona data_path
            data_path: ruta a archivo .mat - opcional si se proporcionan X, Y
            input_dim: dimensión de entrada
            output_dim: dimensión de salida
            num_mixtures: número de componentes de la mezcla gaussiana
            batch_size: tamaño del batch
            lr: learning rate
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_mixtures = num_mixtures
        self.batch_size = batch_size
        self.lr = lr
        self.model = MDN(input_dim, output_dim, num_mixtures)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Cargar datos
        if X is not None and Y is not None:
            self.X_tensor = torch.tensor(X, dtype=torch.float32) if not isinstance(X, torch.Tensor) else X
            self.Y_tensor = torch.tensor(Y, dtype=torch.float32) if not isinstance(Y, torch.Tensor) else Y
        elif data_path is not None:
            self.X_tensor, self.Y_tensor = self._load_data(data_path)
        else:
            raise ValueError("Debe proporcionar X, Y o data_path")
        
        self.dataset = TensorDataset(self.X_tensor, self.Y_tensor)
        self.loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

    def _load_data(self, data_path):
        """Carga datos desde archivo .mat"""
        data = sio.loadmat(data_path)
        X = data["x"]
        y = data["y"]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    @staticmethod
    def mdn_loss(y, pi, mu, sigma):
        m = torch.distributions.Normal(mu, sigma)
        prob = m.log_prob(y.unsqueeze(1).expand_as(mu))
        prob = torch.sum(prob, dim=2)
        prob = torch.exp(prob) * pi
        nll = -torch.log(torch.sum(prob, dim=1) + 1e-10)
        return torch.mean(nll)

    def train(self, epochs=20, log_callback=None):
        """
        Entrena el modelo MDN.
        
        Parameters:
            epochs: número de épocas
            log_callback: función opcional para logging (recibe string)
        """
        def log(message):
            """Helper para logging"""
            print(message)
            if log_callback:
                log_callback(message)
        
        log(f"Iniciando entrenamiento por {epochs} épocas...")
        log("")
        
        for epoch in range(epochs):
            total_loss = 0
            batch_count = 0
            
            for xb, yb in self.loader:
                self.optimizer.zero_grad()
                pi, mu, sigma = self.model(xb)
                loss = self.mdn_loss(yb, pi, mu, sigma)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                batch_count += 1
            
            avg_loss = total_loss / batch_count
            
            # Log cada 5 épocas o en la primera/última época
            if epoch == 0 or epoch == epochs - 1 or (epoch + 1) % 5 == 0:
                message = f"Época {epoch+1}/{epochs} - Loss: {avg_loss:.6f}"
                log(message)
        
        log("")
        log(f"Entrenamiento finalizado. Loss final: {avg_loss:.6f}")

    def save_model(self, path="mdn_model_UNDO.pth"):
        torch.save(self.model.state_dict(), path)

    def sample(self, x_input):
        with torch.no_grad():
            pi, mu, sigma = self.model(x_input)
            categorical = torch.distributions.Categorical(pi)
            idx = categorical.sample().item()
            normal = torch.distributions.Normal(mu[0, idx], sigma[0, idx])
            return normal.sample()

    def get_model(self):
        return self.model
