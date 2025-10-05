"""
Training script for Hybrid Fusion model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.config import *
from src.data.preprocessing import load_protocol_file
from src.data.dataset import HybridSpoofDataset
from src.models.hybrid_fusion import HybridFusionBiLSTM
from src.training.trainer import train_one_epoch
from src.training.evaluator import evaluate
from src.utils.helpers import save_checkpoint, count_parameters, set_seed


def main():
    # Set seed for reproducibility
    set_seed(42)
    
    print("=" * 60)
    print("Hybrid Fusion Training")
    print("=" * 60)
    
    # Load protocol file
    print("\nLoading protocol file...")
    df = load_protocol_file(PROTOCOL_FILE, LABEL_MAP)
    print(f"Total samples: {len(df)}")
    
    # Train-validation split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = HybridSpoofDataset(train_df, CACHE_DIR, MFCC_CACHE_DIR)
    val_dataset = HybridSpoofDataset(val_df, CACHE_DIR, MFCC_CACHE_DIR)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS
    )
    
    # Create model
    print("\nInitializing model...")
    model = HybridFusionBiLSTM(
        mel_input_size=HYBRID_MEL_INPUT_SIZE,
        mfcc_input_size=HYBRID_MFCC_INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT
    )
    model = nn.DataParallel(model)
    model.to(DEVICE)
    
    # Print model info
    total_params, trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    print("\nStarting training...")
    best_val_acc = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        
        # Validate
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(HYBRID_FUSION_MODEL_DIR, "best_model.pth")
            save_checkpoint(model, optimizer, epoch, val_loss, val_acc, save_path)
            print(f"✓ Best model saved! Val Acc: {val_acc:.4f}")
    
    print("\n" + "=" * 60)
    print(f"Training complete! Best Val Accuracy: {best_val_acc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
