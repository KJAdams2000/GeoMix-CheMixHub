"""
CheMixHub Dataset for Ionic Liquid Property Prediction.

This module provides PyTorch Dataset classes for loading the CheMixHub
ionic liquids dataset with 3D conformers for use with GeoSolv.
"""

import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from tqdm import tqdm
from typing import Optional, List, Dict, Tuple


# Element mapping for one-hot encoding
ELEMENT_MAP = {
    1: 0,   # H
    3: 1,   # Li
    5: 2,   # B
    6: 3,   # C
    7: 4,   # N
    8: 5,   # O
    9: 6,   # F
    11: 7,  # Na
    12: 8,  # Mg
    14: 9,  # Si
    15: 10, # P
    16: 11, # S
    17: 12, # Cl
    19: 13, # K
    26: 14, # Fe
    27: 15, # Co
    29: 16, # Cu
    30: 17, # Zn
    35: 18, # Br
    53: 19, # I
}
NUM_ELEMENTS = len(ELEMENT_MAP) + 1  # +1 for unknown


class CheMixHubDataset(Dataset):
    """
    Dataset for CheMixHub ionic liquids data.

    Args:
        data_csv: Path to processed_IlThermoData.csv
        conformers_npz: Path to ionic_liquids_conformers.npz
        property_name: 'Electrical conductivity' or 'Viscosity'
        max_samples: Maximum number of samples to load
        device: Device to load data to
        cache_graphs: Whether to cache graph data (uses more memory but faster)
    """

    def __init__(
        self,
        data_csv: str,
        conformers_npz: str,
        property_name: str = 'Electrical conductivity',
        max_samples: Optional[int] = None,
        device: str = 'cpu',
        cache_graphs: bool = True
    ):
        super().__init__()

        self.property_name = property_name
        self.device = device
        self.cache_graphs = cache_graphs

        # Load conformer data
        print(f"Loading conformers from {conformers_npz}...")
        conformer_data = np.load(conformers_npz, allow_pickle=True)

        self.compound_ids = conformer_data['compound_ids']
        self.coordinates = conformer_data['coordinates']
        self.atomic_numbers = conformer_data['atomic_numbers']
        self.edge_indices = conformer_data['edge_index']
        self.edge_attrs = conformer_data['edge_attr']
        self.is_salt = conformer_data['is_salt']

        # Create compound_id to index mapping
        self.compound_to_idx = {
            int(cid): i for i, cid in enumerate(self.compound_ids)
        }

        # Load property data
        print(f"Loading property data from {data_csv}...")
        df = pd.read_csv(data_csv)

        # Filter by property
        df = df[df['property'] == property_name]
        print(f"Filtered to {len(df)} {property_name} samples")

        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)
            print(f"Limited to {max_samples} samples")

        # Process data
        self.data = self._process_data(df)
        print(f"Final dataset size: {len(self.data)} samples")

        # Cache graphs if requested
        if cache_graphs:
            print("Caching graph data...")
            self._cache_all_graphs()

    def _process_data(self, df: pd.DataFrame) -> List[Dict]:
        """Process dataframe into list of samples."""
        data = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing samples"):
            try:
                # Parse compound IDs and mole fractions
                cmp_ids = ast.literal_eval(row['cmp_ids'])
                mole_fracs = ast.literal_eval(row['cmp_mole_fractions'])

                # Convert to integers (they might be floats in the CSV)
                cmp_ids = [int(cid) for cid in cmp_ids]

                # Check if all compounds have conformers
                if not all(cid in self.compound_to_idx for cid in cmp_ids):
                    continue

                # Get temperature and value
                T = float(row['Temperature, K'])
                value = float(row['value'])  # Already log-transformed

                sample = {
                    'cmp_ids': cmp_ids,
                    'mole_fracs': mole_fracs,
                    'T': T,
                    'value': value,
                }

                data.append(sample)

            except Exception as e:
                # Skip problematic rows
                continue

        return data

    def _cache_all_graphs(self):
        """Pre-compute and cache all molecular graphs."""
        self.graph_cache = {}

        unique_cmp_ids = set()
        for sample in self.data:
            unique_cmp_ids.update(sample['cmp_ids'])

        for cmp_id in tqdm(unique_cmp_ids, desc="Caching graphs"):
            self.graph_cache[cmp_id] = self._create_graph(cmp_id)

    def _create_graph(self, compound_id: int) -> Data:
        """Create a PyG Data object for a compound."""
        idx = self.compound_to_idx[compound_id]

        coords = self.coordinates[idx]
        atomic_nums = self.atomic_numbers[idx]
        edge_idx = self.edge_indices[idx]
        edge_attr = self.edge_attrs[idx]

        # Create node features (one-hot encoding + atomic number normalized)
        node_features = []
        for atom_num in atomic_nums:
            one_hot = [0] * NUM_ELEMENTS
            if atom_num in ELEMENT_MAP:
                one_hot[ELEMENT_MAP[atom_num]] = 1
            else:
                one_hot[-1] = 1  # Unknown element
            node_features.append([atom_num / 50.0] + one_hot)  # Normalized atomic number + one-hot

        x = torch.tensor(node_features, dtype=torch.float32)
        pos = torch.tensor(coords, dtype=torch.float32)
        edge_index = torch.tensor(edge_idx, dtype=torch.long)
        edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32).unsqueeze(1)

        return Data(
            x=x,
            pos=pos,
            edge_index=edge_index,
            edge_attr=edge_attr_tensor,
            is_salt=torch.tensor([self.is_salt[idx]], dtype=torch.long)
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # Get graphs for each component
        graphs = []
        for cmp_id in sample['cmp_ids']:
            if self.cache_graphs:
                graph = self.graph_cache[cmp_id]
            else:
                graph = self._create_graph(cmp_id)
            graphs.append(graph)

        return {
            'graphs': graphs,
            'mole_fracs': torch.tensor(sample['mole_fracs'], dtype=torch.float32),
            'T': torch.tensor(sample['T'], dtype=torch.float32),
            'value': torch.tensor(sample['value'], dtype=torch.float32),
        }


def collate_fn(batch: List[Dict], device: str = 'cpu') -> Dict:
    """
    Collate function for batching CheMixHub samples.

    Args:
        batch: List of samples from __getitem__
        device: Device to move tensors to

    Returns:
        Batched dictionary with all necessary tensors
    """
    # Collect all graphs and create indices
    all_graphs = []
    g2b_indices = []  # Graph to batch mapping
    n2g_indices_list = []  # Node to graph mapping
    n2b_indices_list = []  # Node to batch mapping
    mole_fracs_list = []

    node_offset = 0
    graph_offset = 0

    for batch_idx, sample in enumerate(batch):
        for graph_idx, graph in enumerate(sample['graphs']):
            all_graphs.append(graph)
            g2b_indices.append(batch_idx)

            num_nodes = graph.x.shape[0]
            n2g_indices_list.extend([graph_offset] * num_nodes)
            n2b_indices_list.extend([batch_idx] * num_nodes)

            graph_offset += 1

        mole_fracs_list.append(sample['mole_fracs'])

    # Batch all graphs
    batched_graphs = Batch.from_data_list(all_graphs)

    # Create index tensors
    n2g_indices = torch.tensor(n2g_indices_list, dtype=torch.long, device=device)
    n2b_indices = torch.tensor(n2b_indices_list, dtype=torch.long, device=device)
    g2b_indices = torch.tensor(g2b_indices, dtype=torch.long, device=device)

    # Stack other tensors
    T = torch.stack([s['T'] for s in batch]).to(device)
    values = torch.stack([s['value'] for s in batch]).to(device)

    # Handle variable-length mole fractions by creating concentration feature
    # For simplicity, use the first component's mole fraction as concentration
    c = torch.stack([mf[0] for mf in mole_fracs_list]).to(device)

    return {
        'x': batched_graphs.x.to(device),
        'pos': batched_graphs.pos.to(device),
        'edge_index': batched_graphs.edge_index.to(device),
        'edge_attr': batched_graphs.edge_attr.to(device),
        'n2g_indices': n2g_indices,
        'n2b_indices': n2b_indices,
        'g2b_indices': g2b_indices,
        'T': T,
        'c': c,
        'values': values,
        'batch_size': len(batch),
    }


def create_data_loaders(
    data_csv: str,
    conformers_npz: str,
    property_name: str = 'Electrical conductivity',
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    max_samples: Optional[int] = None,
    device: str = 'cpu',
    num_workers: int = 0,
    seed: int = 42
) -> Tuple:
    """
    Create train, validation, and test data loaders.

    Args:
        data_csv: Path to processed_IlThermoData.csv
        conformers_npz: Path to ionic_liquids_conformers.npz
        property_name: Property to predict
        batch_size: Batch size
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        max_samples: Maximum samples to use
        device: Device
        num_workers: Number of data loading workers
        seed: Random seed

    Returns:
        Tuple of (train_loader, val_loader, test_loader, dataset)
    """
    from torch.utils.data import DataLoader, random_split
    from functools import partial

    # Create dataset
    dataset = CheMixHubDataset(
        data_csv=data_csv,
        conformers_npz=conformers_npz,
        property_name=property_name,
        max_samples=max_samples,
        device='cpu',  # Load to CPU, move to device in collate
        cache_graphs=True
    )

    # Split dataset
    total = len(dataset)
    train_size = int(train_ratio * total)
    val_size = int(val_ratio * total)
    test_size = total - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size], generator=generator
    )

    print(f"Dataset split: train={train_size}, val={val_size}, test={test_size}")

    # Create collate function with device
    collate_with_device = partial(collate_fn, device=device)

    # Create data loaders
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_with_device,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_with_device,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_with_device,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, dataset


if __name__ == '__main__':
    # Test the dataset
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_csv = os.path.join(
        base_dir,
        "chemixhub/datasets/ionic-liquids/processed_data/processed_IlThermoData.csv"
    )
    conformers_npz = os.path.join(base_dir, "data/ionic_liquids_conformers.npz")

    # Test with small sample
    train_loader, val_loader, test_loader, dataset = create_data_loaders(
        data_csv=data_csv,
        conformers_npz=conformers_npz,
        property_name='Electrical conductivity',
        batch_size=8,
        max_samples=1000,
        device='cpu'
    )

    print(f"\nTesting data loader...")
    for batch in train_loader:
        print(f"Batch x shape: {batch['x'].shape}")
        print(f"Batch pos shape: {batch['pos'].shape}")
        print(f"Batch T shape: {batch['T'].shape}")
        print(f"Batch values shape: {batch['values'].shape}")
        print(f"Batch size: {batch['batch_size']}")
        break

    print("\nDataset test passed!")
