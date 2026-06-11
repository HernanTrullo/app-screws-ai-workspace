import sys
sys.path.insert(0, 'e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
import torch.nn as nn
import torch.nn.functional as F

def MGD(t1, t2, t3, t4, t5, t6):
    D3, D4, R2, R3, R4, R5 = 0.425, 0.39225, 0.08920, 0.11, 0.09475, 0.08250
    S1, C1 = np.sin(t1), np.cos(t1)
    S2, C2 = np.sin(t2), np.cos(t2)
    S3, C3 = np.sin(t3), np.cos(t3)
    S4, C4 = np.sin(t4), np.cos(t4)
    S5, C5 = np.sin(t5), np.cos(t5)
    S6, C6 = np.sin(t6), np.cos(t6)
    Px = (R2 + R3 + R4) * S1 - R5 * (C4 * (C1 * C2 * S3 + C1 * C3 * S2) + S4 * (C1 * C2 * C3 - C1 * S2 * S3)) + D4 * (C1 * C2 * C3 - C1 * S2 * S3) + C1 * C2 * D3
    Py = D4 * (C2 * C3 * S1 - S1 * S2 * S3) - R5 * (C4 * (C2 * S1 * S3 + C3 * S1 * S2) + S4 * (C2 * C3 * S1 - S1 * S2 * S3)) - C1 * (R2 + R3 + R4) + C2 * D3 * S1
    Pz = D4 * (C2 * S3 + C3 * S2) + D3 * S2 - R5 * (C4 * (S2 * S3 - C2 * C3) + S4 * (C2 * S3 + C3 * S2))
    return [Px, Py, Pz, 0, 0, 0]

class MDN(nn.Module):
    def __init__(self, input_dim=6, output_dim=4, num_mixtures=6, hidden_dim=256):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.num_mixtures, self.output_dim = num_mixtures, output_dim
        self.pi = nn.Linear(hidden_dim, num_mixtures)
        self.mu = nn.Linear(hidden_dim, num_mixtures * output_dim)
        self.sigma = nn.Linear(hidden_dim, num_mixtures * output_dim)
    def forward(self, x):
        h = self.hidden(x)
        return F.softmax(self.pi(h), dim=-1), self.mu(h).view(-1, self.num_mixtures, self.output_dim), torch.exp(self.sigma(h).view(-1, self.num_mixtures, self.output_dim))

modelo = MDN()
modelo.load_state_dict(torch.load("data/entrenamientos/UR5/mdn_model_UR5_v2_optimized.pth", map_location='cpu'))
modelo.eval()
modelo = modelo.double()

np.random.seed(42)
q_test = np.array([0.5, 1.0, -0.5, 0.0, 0.0, 0.0])
pose_test = MGD(*q_test)
pose_target = np.array(pose_test[:3])

print('UR5 Float64 Test')
print(f'pose_target: {pose_target}')

def opt_func(q, p):
    return np.linalg.norm(np.array(MGD(q[0], q[1], q[2], q[3], 0, 0)[:3]) - p)

entrada = torch.tensor(pose_test, dtype=torch.float64).unsqueeze(0)
with torch.no_grad():
    pi, mu, sigma = modelo(entrada)
q_mdn = mu[0, torch.argmax(pi[0])].cpu().numpy()

result = minimize(opt_func, q_mdn, args=(pose_target,), method='Nelder-Mead', tol=1e-16)
print(f'Error: {result.fun:.6e} m')
if result.fun < 1e-15:
    print('��� ULTRA-PRECISO (< 1e-15 m)')
elif result.fun < 1e-10:
    print('✅ EXCELENTE (< 1e-10 m)')
elif result.fun < 1e-8:
    print('✓ BUENO (< 1e-8 m)')
else:
    print('⚠️ MEJORABLE (> 1e-8 m)')
