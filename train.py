#!/usr/bin/env python3
"""
Training script for GeoSolv model on CheMixHub ionic liquids dataset.

Usage:
    python train.py --property conductivity --epochs 100 --batch_size 32
"""

import os
import sys
import argparse
import json
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from scipy.stats import spearmanr

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.chemixhub_dataset import create_data_loaders, collate_fn
from models.geosol_model import GeoSolv


def parse_args():
    parser = argparse.ArgumentParser(description='Train GeoSolv on CheMixHub')

    # Data
    parser.add_argument('--property', type=str, default='conductivity',
                        choices=['conductivity', 'viscosity'],
                        help='Property to predict')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum samples to use (None for all)')

    # Model
    parser.add_argument('--encoder', type=str, default='EGNN',
                        choices=['EGNN', 'TFN'], help='Molecular encoder')
    parser.add_argument('--readout', type=str, default='arrhenius',
                        choices=['arrhenius', 'vft', 'combined', 'direct'],
                        help='Readout head type')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of encoder layers')
    parser.add_argument('--num_gil_layers', type=int, default=3,
                        help='Number of GIL layers')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-12,
                        help='Weight decay')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    # Device
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu/cuda/mps)')

    # Logging
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Log every N batches')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='Evaluate every N epochs')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')

    return parser.parse_args()


def train_epoch(model, loader, optimizer, criterion, device, args):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_reg = 0
    num_batches = 0

    for batch_idx, batch in enumerate(loader):
        optimizer.zero_grad()

        # Forward pass
        predictions, reg, aux = model(
            batch_x=batch['x'],
            batch_pos=batch['pos'],
            batch_edge_index=batch['edge_index'],
            batch_edge_attr=batch['edge_attr'],
            n2g_indices=batch['n2g_indices'],
            n2b_indices=batch['n2b_indices'],
            g2b_indices=batch['g2b_indices'],
            T=batch['T'],
            c=batch['c'],
        )

        # Compute loss
        loss = criterion(predictions, batch['values'])
        total_loss_batch = loss + 0.01 * reg  # Add regularization

        # Backward pass
        total_loss_batch.backward()
        optimizer.step()

        total_loss += loss.item()
        total_reg += reg.item()
        num_batches += 1

        if batch_idx % args.log_interval == 0:
            print(f"  Batch {batch_idx}/{len(loader)}: loss={loss.item():.4f}, reg={reg.item():.4f}")

    return total_loss / num_batches, total_reg / num_batches


def evaluate(model, loader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            predictions, reg, aux = model(
                batch_x=batch['x'],
                batch_pos=batch['pos'],
                batch_edge_index=batch['edge_index'],
                batch_edge_attr=batch['edge_attr'],
                n2g_indices=batch['n2g_indices'],
                n2b_indices=batch['n2b_indices'],
                g2b_indices=batch['g2b_indices'],
                T=batch['T'],
                c=batch['c'],
            )

            loss = criterion(predictions, batch['values'])
            total_loss += loss.item()

            all_preds.extend(predictions.cpu().numpy())
            all_targets.extend(batch['values'].cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Compute metrics
    mse = np.mean((all_preds - all_targets) ** 2)
    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(mse)

    # Correlation
    r = np.corrcoef(all_preds, all_targets)[0, 1]
    rho, _ = spearmanr(all_preds, all_targets)

    metrics = {
        'loss': total_loss / len(loader),
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r': r,
        'spearman_rho': rho,
    }

    return metrics


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Set device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    elif device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, using CPU")
        device = 'cpu'

    print(f"Using device: {device}")

    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_csv = os.path.join(
        base_dir,
        "chemixhub/datasets/ionic-liquids/processed_data/processed_IlThermoData.csv"
    )
    conformers_npz = os.path.join(base_dir, "data/ionic_liquids_conformers.npz")

    # Property name mapping
    property_map = {
        'conductivity': 'Electrical conductivity',
        'viscosity': 'Viscosity'
    }
    property_name = property_map[args.property]

    # Create data loaders
    print(f"\nLoading data for {property_name}...")
    train_loader, val_loader, test_loader, dataset = create_data_loaders(
        data_csv=data_csv,
        conformers_npz=conformers_npz,
        property_name=property_name,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=device,
        seed=args.seed
    )

    # Get input dimensions from data
    sample_batch = next(iter(train_loader))
    node_input_dim = sample_batch['x'].shape[1]
    edge_attr_dim = sample_batch['edge_attr'].shape[1]

    print(f"\nNode input dim: {node_input_dim}")
    print(f"Edge attr dim: {edge_attr_dim}")

    # Create model
    print("\nCreating model...")
    model = GeoSolv(
        num_layer=args.num_layers,
        node_input_dim=node_input_dim,
        edge_attr_dim=edge_attr_dim,
        hidden_dim=args.hidden_dim,
        num_mlp_layer=3,
        num_atten_layer=3,
        num_atten_head=4,
        num_gil_layer=args.num_gil_layers,
        seq_len=8,
        activation=nn.SiLU(),
        encoder=args.encoder,
        device=device,
        readout_type=args.readout,
        property_type=args.property
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Create checkpoint directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    best_val_loss = float('inf')
    history = []

    for epoch in range(args.epochs):
        start_time = time.time()

        # Train
        train_loss, train_reg = train_epoch(
            model, train_loader, optimizer, criterion, device, args
        )

        epoch_time = time.time() - start_time

        # Evaluate
        if (epoch + 1) % args.eval_interval == 0 or epoch == 0:
            val_metrics = evaluate(model, val_loader, criterion, device)

            print(f"\nEpoch {epoch+1}/{args.epochs} ({epoch_time:.1f}s)")
            print(f"  Train: loss={train_loss:.4f}, reg={train_reg:.4f}")
            print(f"  Val: loss={val_metrics['loss']:.4f}, MAE={val_metrics['mae']:.4f}, "
                  f"R={val_metrics['r']:.4f}, ρ={val_metrics['spearman_rho']:.4f}")

            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_metrics': val_metrics,
                    'args': vars(args),
                }, os.path.join(args.save_dir, 'best_model.pt'))
                print(f"  -> Saved best model (val_loss={best_val_loss:.4f})")

            history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_reg': train_reg,
                'val_metrics': val_metrics,
            })
        else:
            print(f"Epoch {epoch+1}/{args.epochs}: train_loss={train_loss:.4f} ({epoch_time:.1f}s)")

    # Final evaluation on test set
    print("\n" + "="*50)
    print("Final Evaluation on Test Set")
    print("="*50)

    # Load best model
    checkpoint = torch.load(os.path.join(args.save_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"Test Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  MSE: {test_metrics['mse']:.4f}")
    print(f"  MAE: {test_metrics['mae']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  R: {test_metrics['r']:.4f}")
    print(f"  Spearman ρ: {test_metrics['spearman_rho']:.4f}")

    # Save final results
    results = {
        'args': vars(args),
        'history': history,
        'test_metrics': test_metrics,
        'best_val_loss': best_val_loss,
    }

    with open(os.path.join(args.save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to {args.save_dir}/results.json")
    print("Training complete!")


if __name__ == '__main__':
    main()
