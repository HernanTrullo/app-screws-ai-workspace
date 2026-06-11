import scipy.io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import scipy.io as sio





class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=6, num_mixtures=5, hidden_dim=128):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim)
        )
        self.num_mixtures = num_mixtures
        self.output_dim = output_dim

        self.pi = nn.Linear(128, num_mixtures)
        self.mu = nn.Linear(128, num_mixtures * output_dim)
        self.sigma = nn.Linear(128, num_mixtures * output_dim)

    def forward(self, x):
        h = self.hidden(x)
        pi = F.softmax(self.pi(h), dim=1)                      # (B, K)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)  # (B, K, D)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)  # (B, K, D)
        return pi, mu, sigma


def mdn_loss(y, pi, mu, sigma):
    m = torch.distributions.Normal(mu, sigma)
    prob = m.log_prob(y.unsqueeze(1).expand_as(mu))  # (B, K, D)
    prob = torch.sum(prob, dim=2)                    # (B, K)
    prob = torch.exp(prob) * pi                      # (B, K)
    nll = -torch.log(torch.sum(prob, dim=1) + 1e-10) # (B,)
    return torch.mean(nll)




def sample_from_mdn(pi, mu, sigma):
    categorical = torch.distributions.Categorical(pi)
    idx = categorical.sample().item()
    normal = torch.distributions.Normal(mu[0, idx], sigma[0, idx])
    return normal.sample()

if __name__ == "__main__":
    # =========================================
    # Carga de Datos
    # =========================================
    data = sio.loadmat("UR5_dataset.mat")
    X = data["X"]
    y = data["y"]

    X_tensor = torch.tensor(X, dtype=torch.float32)
    Y_tensor = torch.tensor(y, dtype=torch.float32)

    model = MDN(input_dim=6, output_dim=6, num_mixtures=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    dataset = TensorDataset(X_tensor, Y_tensor)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(20):
        total_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pi, mu, sigma = model(xb)
            loss = mdn_loss(yb, pi, mu, sigma)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


    # Guardar pesos
    torch.save(model.state_dict(), "mdn_model_UR5.pth")
