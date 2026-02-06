#!/usr/bin/env python3
"""
Generate 3D low-energy conformers for all molecules using RDKit/ETKDG.

This script processes the CheMixHub compounds.csv file and generates 3D coordinates
for each molecule, storing the results in a numpy archive for use with the GNN model.
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Optional, Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdMolTransforms

# Configuration
ETKDG_PARAMS = AllChem.ETKDGv3()
ETKDG_PARAMS.randomSeed = 42
ETKDG_PARAMS.numThreads = 0  # Use all available threads
ETKDG_PARAMS.useSmallRingTorsions = True
ETKDG_PARAMS.useMacrocycleTorsions = True

# Maximum number of conformers to generate per molecule
MAX_CONFORMERS = 10
# Number of optimization iterations
OPT_ITERATIONS = 500


def smiles_to_3d(smiles: str, num_conformers: int = 1) -> Optional[Tuple[np.ndarray, np.ndarray, List, List]]:
    """
    Convert SMILES to 3D coordinates using RDKit ETKDG.

    Args:
        smiles: SMILES string
        num_conformers: Number of conformers to generate

    Returns:
        Tuple of (coordinates, atomic_numbers, edge_index, edge_attr) or None if failed
    """
    try:
        # Parse SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Add hydrogens
        mol = Chem.AddHs(mol)

        # Generate conformers
        conf_ids = AllChem.EmbedMultipleConfs(
            mol,
            numConfs=num_conformers,
            params=ETKDG_PARAMS
        )

        if len(conf_ids) == 0:
            # Try with less strict parameters
            conf_ids = AllChem.EmbedMultipleConfs(
                mol,
                numConfs=num_conformers,
                randomSeed=42,
                useRandomCoords=True
            )

        if len(conf_ids) == 0:
            return None

        # Optimize conformers and select lowest energy one
        energies = []
        for conf_id in conf_ids:
            try:
                # Use MMFF force field for optimization
                ff = AllChem.MMFFGetMoleculeForceField(
                    mol,
                    AllChem.MMFFGetMoleculeProperties(mol),
                    confId=conf_id
                )
                if ff is not None:
                    ff.Minimize(maxIts=OPT_ITERATIONS)
                    energies.append((conf_id, ff.CalcEnergy()))
                else:
                    # Fallback to UFF
                    ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
                    if ff is not None:
                        ff.Minimize(maxIts=OPT_ITERATIONS)
                        energies.append((conf_id, ff.CalcEnergy()))
            except:
                continue

        if not energies:
            # Just use first conformer without energy calculation
            best_conf_id = conf_ids[0]
        else:
            # Select lowest energy conformer
            best_conf_id = min(energies, key=lambda x: x[1])[0]

        # Extract coordinates
        conf = mol.GetConformer(best_conf_id)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])

        # Extract atomic numbers
        atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])

        # Build edge index (bonds)
        edge_index = [[], []]
        edge_attr = []

        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            # Add both directions
            edge_index[0].extend([i, j])
            edge_index[1].extend([j, i])

            # Bond type as edge attribute
            bond_type = bond.GetBondTypeAsDouble()
            edge_attr.extend([bond_type, bond_type])

        edge_index = np.array(edge_index, dtype=np.int64)
        edge_attr = np.array(edge_attr, dtype=np.float32)

        return coords, atomic_numbers, edge_index, edge_attr

    except Exception as e:
        print(f"Error processing SMILES '{smiles}': {e}")
        return None


def process_compounds(
    compounds_csv: str,
    output_path: str,
    num_conformers: int = 1
) -> Dict:
    """
    Process all compounds from the CSV file.

    Args:
        compounds_csv: Path to compounds.csv
        output_path: Path to save the output .npz file
        num_conformers: Number of conformers to generate per molecule

    Returns:
        Dictionary of processing statistics
    """
    # Load compounds
    df = pd.read_csv(compounds_csv)
    print(f"Loaded {len(df)} compounds from {compounds_csv}")

    # Initialize storage
    results = {
        'compound_ids': [],
        'names': [],
        'smiles_list': [],
        'coordinates': [],
        'atomic_numbers': [],
        'edge_index': [],
        'edge_attr': [],
        'is_salt': [],
        'num_atoms': [],
        'failed_smiles': []
    }

    # Process each compound
    success_count = 0
    fail_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating 3D conformers"):
        compound_id = row['compound_id']
        smiles = row['smiles']
        name = row.get('name', '')
        is_salt = row.get('salt', 0)

        result = smiles_to_3d(smiles, num_conformers)

        if result is not None:
            coords, atomic_nums, edge_idx, edge_attr = result

            results['compound_ids'].append(compound_id)
            results['names'].append(name)
            results['smiles_list'].append(smiles)
            results['coordinates'].append(coords)
            results['atomic_numbers'].append(atomic_nums)
            results['edge_index'].append(edge_idx)
            results['edge_attr'].append(edge_attr)
            results['is_salt'].append(is_salt)
            results['num_atoms'].append(len(atomic_nums))

            success_count += 1
        else:
            results['failed_smiles'].append((compound_id, smiles))
            fail_count += 1

    # Convert to numpy arrays where possible
    results['compound_ids'] = np.array(results['compound_ids'])
    results['names'] = np.array(results['names'], dtype=object)
    results['smiles_list'] = np.array(results['smiles_list'], dtype=object)
    results['is_salt'] = np.array(results['is_salt'])
    results['num_atoms'] = np.array(results['num_atoms'])

    # For variable-length arrays, store as lists (to be converted to object arrays properly)
    # Create empty object arrays and fill them
    n = len(results['coordinates'])

    coords_arr = np.empty(n, dtype=object)
    for i, c in enumerate(results['coordinates']):
        coords_arr[i] = c
    results['coordinates'] = coords_arr

    atomic_arr = np.empty(n, dtype=object)
    for i, a in enumerate(results['atomic_numbers']):
        atomic_arr[i] = a
    results['atomic_numbers'] = atomic_arr

    edge_idx_arr = np.empty(n, dtype=object)
    for i, e in enumerate(results['edge_index']):
        edge_idx_arr[i] = e
    results['edge_index'] = edge_idx_arr

    edge_attr_arr = np.empty(n, dtype=object)
    for i, e in enumerate(results['edge_attr']):
        edge_attr_arr[i] = e
    results['edge_attr'] = edge_attr_arr

    failed_arr = np.empty(len(results['failed_smiles']), dtype=object)
    for i, f in enumerate(results['failed_smiles']):
        failed_arr[i] = f
    results['failed_smiles'] = failed_arr

    # Save to npz
    np.savez(output_path, **results)
    print(f"\nSaved conformers to {output_path}")

    stats = {
        'total': len(df),
        'success': success_count,
        'failed': fail_count,
        'success_rate': success_count / len(df) * 100
    }

    print(f"\nProcessing Statistics:")
    print(f"  Total compounds: {stats['total']}")
    print(f"  Successfully processed: {stats['success']}")
    print(f"  Failed: {stats['failed']}")
    print(f"  Success rate: {stats['success_rate']:.1f}%")

    if fail_count > 0:
        print(f"\nFailed SMILES saved in the output file under 'failed_smiles' key")

    return stats


def main():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    compounds_csv = os.path.join(
        base_dir,
        "chemixhub/datasets/ionic-liquids/processed_data/compounds.csv"
    )

    output_dir = os.path.join(base_dir, "data")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "ionic_liquids_conformers.npz")

    # Process compounds
    stats = process_compounds(
        compounds_csv=compounds_csv,
        output_path=output_path,
        num_conformers=MAX_CONFORMERS
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
