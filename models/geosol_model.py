"""
GeoSolv: Geometric Deep Learning for Electrolyte Property Prediction

A Set-SE(3) Equivariant GNN based on GeoMix architecture with Arrhenius readout head
for predicting ionic conductivity and viscosity of chemical mixtures.

Key features:
1. SE(3)-equivariant molecular encoding with EGNN/TFN
2. Geometric Interaction Layers (GIL) for inter-molecular interactions
3. Arrhenius-constrained readout for physics-informed temperature dependence
4. Support for mixture property prediction (multiple components)
"""

import math
import torch
from torch import nn
from torch_scatter import scatter_mean

from models.modules.EGNN import EGNN
from models.utils.TFN import TFN as TFNModel
from models.utils.mlp import BaseMLP, BaseMLP_2
from models.utils.transformer import BaseTransformer
from models.utils.scatter import scatter_batch
from models.utils.frame_building_sc import build_paf_frame
from models.utils.edge_index_gen import get_intergraph_edge_index
from models.utils.GIL_sc import GIL
from models.arrhenius_head import ArrheniusHead, CombinedArrheniusHead, VFTHead


class GeoSolv(nn.Module):
    """
    GeoSolv: Geometric Solver for Electrolyte Properties.

    Architecture:
    1. Molecular Encoder (EGNN or TFN) - encodes each molecule's 3D structure
    2. Geometric Interaction Layers - models inter-molecular interactions
    3. Transformer - aggregates molecular representations
    4. Arrhenius Readout - physics-constrained temperature-dependent prediction

    Args:
        num_layer: Number of encoder layers
        node_input_dim: Node feature dimension
        edge_attr_dim: Edge attribute dimension
        hidden_dim: Hidden representation dimension
        num_mlp_layer: Number of MLP layers in readout
        num_atten_layer: Number of transformer layers
        num_atten_head: Number of attention heads
        num_gil_layer: Number of geometric interaction layers
        seq_len: Maximum sequence length for transformer
        activation: Activation function
        encoder: 'EGNN' or 'TFN'
        device: Device to use
        readout_type: 'arrhenius', 'vft', 'combined', or 'direct'
        property_type: 'conductivity' or 'viscosity'
    """

    def __init__(
        self,
        num_layer: int = 4,
        node_input_dim: int = 14,
        edge_attr_dim: int = 1,
        hidden_dim: int = 64,
        num_mlp_layer: int = 3,
        num_atten_layer: int = 3,
        num_atten_head: int = 4,
        num_gil_layer: int = 3,
        seq_len: int = 8,
        activation: nn.Module = nn.SiLU(),
        encoder: str = 'EGNN',
        device: str = 'cpu',
        readout_type: str = 'arrhenius',
        property_type: str = 'conductivity'
    ):
        super(GeoSolv, self).__init__()

        self.d = hidden_dim
        self.num_layer = num_layer
        self.num_gil_layer = num_gil_layer
        self.seq_len = seq_len
        self.noisy_sigma = 0.3
        self.act = activation
        self.device = device
        self.readout_type = readout_type
        self.property_type = property_type

        # Molecular Encoder
        if encoder == 'EGNN':
            self.encoder = EGNN(
                num_layer=num_layer,
                node_input_dim=node_input_dim,
                edge_attr_dim=edge_attr_dim,
                hidden_dim=hidden_dim,
                activation=activation,
                device=device
            )
        elif encoder == 'TFN':
            self.encoder = TFNModel(
                num_layer=num_layer,
                node_input_dim=node_input_dim,
                edge_attr_dim=edge_attr_dim,
                hidden_dim=hidden_dim,
                activation=activation,
                require_vel=False,
                device=device
            )
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

        # Geometric Interaction Layers
        self.GIL = nn.ModuleList()
        for _ in range(num_gil_layer):
            self.GIL.append(GIL(hidden_dim, activation, device))

        # Transformer for aggregating molecular representations
        self.transformer = BaseTransformer(
            hidden_dim, hidden_dim, hidden_dim,
            num_layer=num_atten_layer,
            num_heads=num_atten_head,
            activation=nn.SiLU(),
            residual=False,
            last_act=False,
            max_seq_len=seq_len
        )

        # Feature processing MLP
        # Input: hidden_dim (from transformer) + 1 (concentration)
        self.feature_mlp = BaseMLP_2(
            hidden_dim + 1, hidden_dim, hidden_dim,
            num_layer=num_mlp_layer,
            activation=activation,
            residual=False,  # Can't use residual when input != output
            last_act=True
        )

        # Readout Head
        if readout_type == 'arrhenius':
            self.readout = ArrheniusHead(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                activation=activation,
                property_type=property_type
            )
        elif readout_type == 'vft':
            self.readout = VFTHead(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                activation=activation,
                property_type=property_type
            )
        elif readout_type == 'combined':
            self.readout = CombinedArrheniusHead(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                activation=activation,
                property_type=property_type
            )
        elif readout_type == 'direct':
            # Direct MLP prediction (no physics constraints)
            self.readout = nn.Sequential(
                BaseMLP_2(
                    hidden_dim + 2, hidden_dim, 1,  # +2 for T and 1/T
                    num_layer=num_mlp_layer,
                    activation=activation,
                    residual=False,
                    last_act=False
                )
            )
        else:
            raise ValueError(f"Unknown readout type: {readout_type}")

        self.to(device)

    def encode_molecules(self, x: torch.Tensor, pos: torch.Tensor,
                         edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """
        Encode molecular structures with noise augmentation.

        Args:
            x: Node features [num_atoms, node_input_dim]
            pos: Atomic positions [num_atoms, 3]
            edge_index: Bond connectivity [2, num_bonds]
            edge_attr: Bond features [num_bonds, edge_attr_dim]

        Returns:
            h: Atom embeddings [num_atoms, hidden_dim]
            pos_updated: Updated positions [num_atoms, 3]
        """
        # Add noise for regularization
        pos_noisy = pos + torch.randn_like(pos) * self.noisy_sigma

        # Concatenate original and noisy versions
        x_cat = torch.cat([x, x], dim=0)
        pos_cat = torch.cat([pos, pos_noisy], dim=0)
        edge_index_cat = torch.cat([
            edge_index,
            edge_index + x.shape[0]
        ], dim=1)
        edge_attr_cat = torch.cat([edge_attr, edge_attr], dim=0)

        # Encode
        h_cat, pos_cat = self.encoder(x_cat, pos_cat, edge_index_cat, edge_attr_cat)

        # Split
        h = h_cat[:x.shape[0]]
        pos_updated = pos_cat[:x.shape[0]]
        pos_denoised = pos_cat[x.shape[0]:]

        return h, pos_updated, pos_denoised

    def forward(
        self,
        batch_x: torch.Tensor,
        batch_pos: torch.Tensor,
        batch_edge_index: torch.Tensor,
        batch_edge_attr: torch.Tensor,
        n2g_indices: torch.Tensor,
        n2b_indices: torch.Tensor,
        g2b_indices: torch.Tensor,
        T: torch.Tensor,
        c: torch.Tensor,
        original_pos: torch.Tensor = None
    ):
        """
        Forward pass for mixture property prediction.

        Args:
            batch_x: Batched node features [total_atoms, node_input_dim]
            batch_pos: Batched atomic positions [total_atoms, 3]
            batch_edge_index: Batched edge indices [2, total_edges]
            batch_edge_attr: Batched edge attributes [total_edges, edge_attr_dim]
            n2g_indices: Node-to-graph mapping [total_atoms]
            n2b_indices: Node-to-batch mapping [total_atoms]
            g2b_indices: Graph-to-batch mapping [total_graphs]
            T: Temperature in Kelvin [batch_size]
            c: Concentration [batch_size]
            original_pos: Original positions for denoising loss [total_atoms, 3]

        Returns:
            Tuple of (prediction, regularization_loss, auxiliary_outputs)
        """
        if original_pos is None:
            original_pos = batch_pos.clone()

        # Encode molecules
        h_atom, pos_updated, pos_denoised = self.encode_molecules(
            batch_x, batch_pos, batch_edge_index, batch_edge_attr
        )

        # Build frame for geometric operations
        F_graph = build_paf_frame(pos_updated, n2g_indices).detach()
        F = F_graph[n2g_indices].detach()

        # Get inter-molecular edges
        inter_edge_index = get_intergraph_edge_index(n2g_indices, n2b_indices)

        # Apply Geometric Interaction Layers
        v_atom = torch.zeros_like(pos_updated)
        for gil_layer in self.GIL:
            h_atom, _ = gil_layer(h_atom, pos_updated, v_atom, inter_edge_index, F)

        # Aggregate to graph level
        h_graph = scatter_mean(h_atom, n2g_indices, dim=0)

        # Scatter to batch level with fixed sequence length
        batch_size = int(n2b_indices.max().item()) + 1
        h_batch = scatter_batch(h_graph, g2b_indices, batch_size, self.seq_len)

        # Apply transformer
        h_sample = self.transformer(h_batch)

        # Add concentration feature
        c_expanded = c.unsqueeze(1) if c.dim() == 1 else c
        h_with_c = torch.cat([h_sample, c_expanded], dim=1)

        # Process features
        h_processed = self.feature_mlp(h_with_c)

        # Apply readout head
        if self.readout_type == 'direct':
            T_features = torch.cat([T.unsqueeze(1), (1.0 / T).unsqueeze(1)], dim=1)
            h_with_T = torch.cat([h_processed, T_features], dim=1)
            prediction = self.readout(h_with_T).squeeze(1)
            aux_outputs = {}
        elif self.readout_type == 'combined':
            prediction, E_a, ln_A, correction = self.readout(h_processed, T)
            aux_outputs = {'E_a': E_a, 'ln_A': ln_A, 'correction': correction}
        elif self.readout_type == 'vft':
            prediction, B, T_0, ln_A = self.readout(h_processed, T)
            aux_outputs = {'B': B, 'T_0': T_0, 'ln_A': ln_A}
        else:  # arrhenius
            prediction, E_a, ln_A = self.readout(h_processed, T)
            aux_outputs = {'E_a': E_a, 'ln_A': ln_A}

        # Compute denoising regularization loss
        reg_denoise = torch.norm(pos_denoised - original_pos, p='fro') / batch_pos.shape[0]
        reg = reg_denoise * 128

        return prediction, reg, aux_outputs


class GeoSolvSimple(nn.Module):
    """
    Simplified GeoSolv for single-component property prediction.

    This version is simpler and doesn't use the GIL layers,
    suitable for predicting properties of individual molecules
    or simple mixtures without complex inter-molecular interactions.
    """

    def __init__(
        self,
        num_layer: int = 4,
        node_input_dim: int = 14,
        edge_attr_dim: int = 1,
        hidden_dim: int = 64,
        num_mlp_layer: int = 3,
        activation: nn.Module = nn.SiLU(),
        encoder: str = 'EGNN',
        device: str = 'cpu',
        readout_type: str = 'arrhenius',
        property_type: str = 'conductivity'
    ):
        super(GeoSolvSimple, self).__init__()

        self.d = hidden_dim
        self.device = device
        self.readout_type = readout_type

        # Molecular Encoder
        if encoder == 'EGNN':
            self.encoder = EGNN(
                num_layer=num_layer,
                node_input_dim=node_input_dim,
                edge_attr_dim=edge_attr_dim,
                hidden_dim=hidden_dim,
                activation=activation,
                device=device
            )
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

        # Feature processing
        self.feature_mlp = BaseMLP_2(
            hidden_dim + 1, hidden_dim, hidden_dim,  # +1 for concentration/fraction
            num_layer=num_mlp_layer,
            activation=activation,
            residual=True,
            last_act=True
        )

        # Readout Head
        if readout_type == 'arrhenius':
            self.readout = ArrheniusHead(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                activation=activation,
                property_type=property_type
            )
        else:
            self.readout = nn.Sequential(
                nn.Linear(hidden_dim + 2, hidden_dim),
                activation,
                nn.Linear(hidden_dim, 1)
            )

        self.to(device)

    def forward(self, x, pos, edge_index, edge_attr, batch_idx, T, c):
        """
        Forward pass.

        Args:
            x: Node features [num_atoms, node_input_dim]
            pos: Atomic positions [num_atoms, 3]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_attr_dim]
            batch_idx: Batch indices for atoms [num_atoms]
            T: Temperature [batch_size]
            c: Concentration/mole fraction [batch_size]

        Returns:
            prediction, auxiliary_outputs
        """
        # Encode
        h, pos_out = self.encoder(x, pos, edge_index, edge_attr)

        # Pool to graph level
        h_graph = scatter_mean(h, batch_idx, dim=0)

        # Add concentration
        c_expanded = c.unsqueeze(1) if c.dim() == 1 else c
        h_with_c = torch.cat([h_graph, c_expanded], dim=1)

        # Process
        h_processed = self.feature_mlp(h_with_c)

        # Predict
        if self.readout_type == 'arrhenius':
            prediction, E_a, ln_A = self.readout(h_processed, T)
            aux_outputs = {'E_a': E_a, 'ln_A': ln_A}
        else:
            T_features = torch.cat([T.unsqueeze(1), (1.0 / T).unsqueeze(1)], dim=1)
            h_with_T = torch.cat([h_processed, T_features], dim=1)
            prediction = self.readout(h_with_T).squeeze(1)
            aux_outputs = {}

        return prediction, aux_outputs
