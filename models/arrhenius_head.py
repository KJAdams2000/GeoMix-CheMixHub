"""
Arrhenius Readout Head for Physics-Constrained Property Prediction.

The Arrhenius equation models temperature dependence of rate constants and transport properties:

    k = A * exp(-Ea / (R * T))
    ln(k) = ln(A) - Ea / (R * T)

Where:
    - k: rate constant or transport property (conductivity, viscosity)
    - A: pre-exponential factor (frequency factor)
    - Ea: activation energy (J/mol)
    - R: gas constant (8.314 J/(mol·K))
    - T: temperature (K)

For ionic conductivity (σ) and viscosity (η):
    - ln(σ) = ln(σ_0) - Ea_σ / (R * T)
    - ln(η) = ln(η_0) + Ea_η / (R * T)  [Note: viscosity has opposite sign]

The Arrhenius readout head learns Ea and ln(A) as latent molecular parameters,
then combines with temperature for the final prediction. This provides:
    1. Physical interpretability (learned activation energies)
    2. Better temperature extrapolation
    3. Physics-constrained predictions
"""

import torch
import torch.nn as nn
import math

# Gas constant in J/(mol·K)
R_GAS = 8.314


class ArrheniusHead(nn.Module):
    """
    Arrhenius readout head that predicts activation energy and pre-exponential factor.

    The model learns:
        - E_a: Activation energy (scaled, in kJ/mol)
        - ln_A: Log of pre-exponential factor

    And computes:
        ln(property) = ln_A - E_a * 1000 / (R * T)

    Args:
        input_dim: Dimension of input molecular features
        hidden_dim: Hidden layer dimension
        num_layers: Number of MLP layers
        activation: Activation function
        property_type: 'conductivity' or 'viscosity' (affects sign)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        activation: nn.Module = nn.SiLU(),
        property_type: str = 'conductivity'
    ):
        super().__init__()

        self.property_type = property_type

        # Sign for Arrhenius equation: negative for conductivity, positive for viscosity
        self.sign = -1.0 if property_type == 'conductivity' else 1.0

        # MLP for predicting activation energy (E_a in kJ/mol)
        layers_ea = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers_ea.append(nn.Linear(in_dim, hidden_dim))
            layers_ea.append(activation)
            in_dim = hidden_dim
        layers_ea.append(nn.Linear(in_dim, 1))
        # Use softplus to ensure positive activation energy
        layers_ea.append(nn.Softplus())
        self.mlp_ea = nn.Sequential(*layers_ea)

        # MLP for predicting ln(A) (pre-exponential factor)
        layers_ln_a = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers_ln_a.append(nn.Linear(in_dim, hidden_dim))
            layers_ln_a.append(activation)
            in_dim = hidden_dim
        layers_ln_a.append(nn.Linear(in_dim, 1))
        self.mlp_ln_a = nn.Sequential(*layers_ln_a)

        # Initialize weights for reasonable starting values
        self._init_weights()

    def _init_weights(self):
        """Initialize weights for reasonable starting predictions."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, h: torch.Tensor, T: torch.Tensor) -> tuple:
        """
        Forward pass.

        Args:
            h: Molecular features [batch_size, input_dim]
            T: Temperature in Kelvin [batch_size] or [batch_size, 1]

        Returns:
            Tuple of (predicted_property, E_a, ln_A)
            - predicted_property: ln(property) values [batch_size]
            - E_a: Activation energy in kJ/mol [batch_size]
            - ln_A: Log pre-exponential factor [batch_size]
        """
        # Ensure T has correct shape
        if T.dim() == 1:
            T = T.unsqueeze(1)

        # Predict activation energy (in kJ/mol, positive)
        E_a = self.mlp_ea(h)  # [batch_size, 1]

        # Predict ln(A)
        ln_A = self.mlp_ln_a(h)  # [batch_size, 1]

        # Arrhenius equation: ln(k) = ln(A) + sign * E_a * 1000 / (R * T)
        # E_a is in kJ/mol, multiply by 1000 to get J/mol
        # For conductivity: ln(σ) = ln(A) - E_a / (R * T)
        # For viscosity: ln(η) = ln(A) + E_a / (R * T)
        ln_property = ln_A + self.sign * (E_a * 1000.0) / (R_GAS * T)

        return ln_property.squeeze(1), E_a.squeeze(1), ln_A.squeeze(1)


class VFTHead(nn.Module):
    """
    Vogel-Fulcher-Tammann (VFT) readout head for glass-forming liquids.

    The VFT equation is often better than Arrhenius for ionic liquids:

        ln(property) = ln(A) - B / (T - T_0)

    Where:
        - A: pre-exponential factor
        - B: pseudo-activation energy (K)
        - T_0: Vogel temperature (K), where property diverges

    Args:
        input_dim: Dimension of input molecular features
        hidden_dim: Hidden layer dimension
        num_layers: Number of MLP layers
        activation: Activation function
        property_type: 'conductivity' or 'viscosity'
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        activation: nn.Module = nn.SiLU(),
        property_type: str = 'conductivity'
    ):
        super().__init__()

        self.property_type = property_type
        self.sign = -1.0 if property_type == 'conductivity' else 1.0

        # MLP for predicting B (pseudo-activation energy in K)
        layers_b = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers_b.append(nn.Linear(in_dim, hidden_dim))
            layers_b.append(activation)
            in_dim = hidden_dim
        layers_b.append(nn.Linear(in_dim, 1))
        layers_b.append(nn.Softplus())  # Ensure positive
        self.mlp_b = nn.Sequential(*layers_b)

        # MLP for predicting ln(A)
        layers_ln_a = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers_ln_a.append(nn.Linear(in_dim, hidden_dim))
            layers_ln_a.append(activation)
            in_dim = hidden_dim
        layers_ln_a.append(nn.Linear(in_dim, 1))
        self.mlp_ln_a = nn.Sequential(*layers_ln_a)

        # MLP for predicting T_0 (Vogel temperature)
        layers_t0 = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers_t0.append(nn.Linear(in_dim, hidden_dim))
            layers_t0.append(activation)
            in_dim = hidden_dim
        layers_t0.append(nn.Linear(in_dim, 1))
        # T_0 should be positive and less than typical measurement temperatures
        # Using sigmoid scaled to reasonable range (100-300 K)
        self.mlp_t0 = nn.Sequential(*layers_t0)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, h: torch.Tensor, T: torch.Tensor) -> tuple:
        """
        Forward pass.

        Args:
            h: Molecular features [batch_size, input_dim]
            T: Temperature in Kelvin [batch_size] or [batch_size, 1]

        Returns:
            Tuple of (predicted_property, B, T_0, ln_A)
        """
        if T.dim() == 1:
            T = T.unsqueeze(1)

        B = self.mlp_b(h)  # [batch_size, 1]
        ln_A = self.mlp_ln_a(h)  # [batch_size, 1]

        # T_0 in range [100, 300] K, ensuring T - T_0 > 0 for typical temperatures
        T_0_raw = self.mlp_t0(h)
        T_0 = 100.0 + 200.0 * torch.sigmoid(T_0_raw)  # [batch_size, 1]

        # VFT equation: ln(property) = ln(A) + sign * B / (T - T_0)
        # Add small epsilon to avoid division by zero
        eps = 1e-6
        ln_property = ln_A + self.sign * B / (T - T_0 + eps)

        return ln_property.squeeze(1), B.squeeze(1), T_0.squeeze(1), ln_A.squeeze(1)


class CombinedArrheniusHead(nn.Module):
    """
    Combined readout head that uses both Arrhenius physics and direct prediction.

    This head combines:
    1. Physics-based Arrhenius prediction for temperature dependence
    2. A correction term learned directly from data

    Output = Arrhenius_prediction + learned_correction

    This allows the model to capture physics while also learning
    deviations from ideal Arrhenius behavior.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        activation: nn.Module = nn.SiLU(),
        property_type: str = 'conductivity'
    ):
        super().__init__()

        # Arrhenius component
        self.arrhenius = ArrheniusHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            property_type=property_type
        )

        # Correction term MLP (takes features + temperature)
        layers_corr = []
        in_dim = input_dim + 2  # features + T + 1/T
        for i in range(num_layers - 1):
            layers_corr.append(nn.Linear(in_dim, hidden_dim))
            layers_corr.append(activation)
            in_dim = hidden_dim
        layers_corr.append(nn.Linear(in_dim, 1))
        self.mlp_correction = nn.Sequential(*layers_corr)

        # Learnable weight for combining Arrhenius and correction
        self.alpha = nn.Parameter(torch.tensor(0.9))  # Start with mostly Arrhenius

    def forward(self, h: torch.Tensor, T: torch.Tensor) -> tuple:
        """
        Forward pass.

        Args:
            h: Molecular features [batch_size, input_dim]
            T: Temperature in Kelvin [batch_size] or [batch_size, 1]

        Returns:
            Tuple of (predicted_property, E_a, ln_A, correction)
        """
        if T.dim() == 1:
            T = T.unsqueeze(1)

        # Get Arrhenius prediction
        ln_prop_arrh, E_a, ln_A = self.arrhenius(h, T)

        # Compute correction term
        T_features = torch.cat([T, 1.0 / T], dim=1)
        h_with_T = torch.cat([h, T_features], dim=1)
        correction = self.mlp_correction(h_with_T).squeeze(1)

        # Combine with learnable weight
        alpha = torch.sigmoid(self.alpha)  # Ensure alpha in [0, 1]
        ln_property = alpha * ln_prop_arrh + (1 - alpha) * correction

        return ln_property, E_a, ln_A, correction
