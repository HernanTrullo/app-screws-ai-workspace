"""
Arquitecturas MDN flexibles para diferentes robots.
Soporta múltiples configuraciones: dimensiones variables, activaciones, normalización.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MDN_Base(nn.Module):
    """
    Arquitectura base MDN con ReLU.
    Compatible con: R700, PUMA, ENDO
    """
    def __init__(self, input_dim=6, output_dim=5, num_mixtures=5, hidden_dim=128):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_mixtures = num_mixtures
        self.hidden_dim = hidden_dim
        
        # Capas ocultas
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Capas de salida para mixture density
        self.pi = nn.Linear(hidden_dim, num_mixtures)
        self.mu = nn.Linear(hidden_dim, num_mixtures * output_dim)
        self.sigma = nn.Linear(hidden_dim, num_mixtures * output_dim)

    def forward(self, x):
        """
        Forward pass del MDN.
        
        Args:
            x: tensor de entrada [batch_size, input_dim]
            
        Returns:
            pi: probabilidades de mixtura [batch_size, num_mixtures]
            mu: medias [batch_size, num_mixtures, output_dim]
            sigma: desviaciones estándar [batch_size, num_mixtures, output_dim]
        """
        h = self.hidden(x)
        
        # Probabilidades de cada componente (softmax)
        pi = F.softmax(self.pi(h), dim=1)
        
        # Medias y desviaciones estándar
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        
        return pi, mu, sigma


class MDN_UR5(nn.Module):
    """
    Arquitectura MDN específica para UR5 con GELU + BatchNorm (Sequential).
    Estructura: Linear → GELU → BatchNorm → Linear → GELU → BatchNorm
    """
    def __init__(self, input_dim=6, output_dim=6, num_mixtures=8, hidden_dim=128):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_mixtures = num_mixtures
        self.hidden_dim = hidden_dim
        
        # Capas ocultas con GELU y BatchNorm en Sequential
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),       # hidden.0
            nn.GELU(),                               # hidden.1
            nn.BatchNorm1d(hidden_dim),              # hidden.2
            nn.Linear(hidden_dim, hidden_dim),       # hidden.3
            nn.GELU(),                               # hidden.4
            nn.BatchNorm1d(hidden_dim)               # hidden.5
        )
        
        # Capas de salida para mixture density
        self.pi = nn.Linear(hidden_dim, num_mixtures)
        self.mu = nn.Linear(hidden_dim, num_mixtures * output_dim)
        self.sigma = nn.Linear(hidden_dim, num_mixtures * output_dim)

    def forward(self, x):
        """
        Forward pass del MDN con GELU y BatchNorm.
        
        Args:
            x: tensor de entrada [batch_size, input_dim]
            
        Returns:
            pi: probabilidades de mixtura [batch_size, num_mixtures]
            mu: medias [batch_size, num_mixtures, output_dim]
            sigma: desviaciones estándar [batch_size, num_mixtures, output_dim]
        """
        h = self.hidden(x)
        
        # Salidas
        pi = F.softmax(self.pi(h), dim=1)
        mu = self.mu(h).view(-1, self.num_mixtures, self.output_dim)
        sigma = torch.exp(self.sigma(h)).view(-1, self.num_mixtures, self.output_dim)
        
        return pi, mu, sigma


def create_mdn_from_config(config: dict) -> nn.Module:
    """
    Factory para crear MDN según configuración del registry.
    
    Args:
        config: diccionario con configuración del modelo
                Debe contener:
                - 'name': nombre del robot
                - 'architecture' con:
                  - input_dim
                  - output_dim
                  - num_mixtures
                  - hidden_dim
                  - activation (opcional)
    
    Returns:
        Modelo MDN instanciado
        
    Example:
        >>> config = {
        ...     'name': 'UR5',
        ...     'architecture': {
        ...         'input_dim': 6,
        ...         'output_dim': 4,
        ...         'num_mixtures': 6,
        ...         'hidden_dim': 128,
        ...         'activation': 'ReLU'
        ...     }
        ... }
        >>> model = create_mdn_from_config(config)
    """
    arch = config['architecture']
    input_dim = arch['input_dim']
    output_dim = arch['output_dim']
    num_mixtures = arch['num_mixtures']
    hidden_dim = arch['hidden_dim']
    
    # UR5 usa arquitectura especial con BatchNorm
    robot_name = config.get('name', '')
    if robot_name == 'UR5':
        model = MDN_UR5(
            input_dim=input_dim,
            output_dim=output_dim,
            num_mixtures=num_mixtures,
            hidden_dim=hidden_dim
        )
    else:
        # Arquitectura base para todos los demás (R700, PUMA, ENDO)
        model = MDN_Base(
            input_dim=input_dim,
            output_dim=output_dim,
            num_mixtures=num_mixtures,
            hidden_dim=hidden_dim
        )
    
    return model


def get_architecture_info(model: nn.Module) -> dict:
    """
    Extrae información de la arquitectura de un modelo MDN.
    
    Args:
        model: modelo MDN
        
    Returns:
        Diccionario con información de la arquitectura
    """
    return {
        'input_dim': model.input_dim,
        'output_dim': model.output_dim,
        'num_mixtures': model.num_mixtures,
        'hidden_dim': model.hidden_dim,
        'model_type': type(model).__name__,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
    }
