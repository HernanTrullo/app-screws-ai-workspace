import scipy.io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# =========================================
# Carga de Datos
# =========================================
if __name__ == "__main__":
    data = scipy.io.loadmat("resultados_python.mat")
    X = data["X"][:, 0:3]
    y = data["y"][:, 0:3]

    X_tensor = torch.tensor(X, dtype=torch.float32)
    Y_tensor = torch.tensor(y, dtype=torch.float32)


# =========================================
# Definición del Modelo MDN
# =========================================
class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=4, num_mixtures=6):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        self.num_mixtures = num_mixtures
        self.output_dim = output_dim
        self.pi = nn.Linear(256, num_mixtures)
        self.mu = nn.Linear(256, num_mixtures * output_dim)
        self.sigma = nn.Linear(256, num_mixtures * output_dim)

    def forward(self, x):
        h = self.hidden(x)
        pi = F.softmax(self.pi(h), dim=1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        return pi, mu, sigma

# =========================================
# Función de Pérdida MDN
# =========================================
def mdn_loss(y, pi, mu, sigma):
    m = torch.distributions.Normal(mu, sigma)
    log_prob = m.log_prob(y.unsqueeze(1).expand_as(mu))
    log_prob = torch.sum(log_prob, dim=2)
    prob = torch.exp(log_prob) * pi
    nll = -torch.log(torch.sum(prob, dim=1) + 1e-10)
    return torch.mean(nll)

if __name__ == "__main__":
    # =========================================
    # Entrenamiento del Modelo
    # =========================================
    model = MDN(input_dim=3, output_dim=3, num_mixtures=3)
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

    # =========================================
    # Función para muestreo desde el MDN
    # =========================================
    def sample_from_mdn(pi, mu, sigma):
        categorical = torch.distributions.Categorical(pi)
        idx = categorical.sample().item()
        normal = torch.distributions.Normal(mu[0, idx], sigma[0, idx])
        return normal.sample()

    # =========================================
    # Guardado de Pesos
    # =========================================
    torch.save(model.state_dict(), "final_mdn_model_puma.pth")