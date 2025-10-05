"""
Training script for Late Fusion models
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
from src.data.dataset import MelSpoofDataset, MFCCSpoofDataset
from src.models.late_fusion import LateFusionBiLSTM
from src.training.trainer import train_late_fusion_epoch
from src.training.evaluator import evaluate_late_fusion
from src.utils.helpers import save_checkpoint, count_parameters, set_seed


def main():
    # Set seed for reproducibility
    set_seed(42)
    
    print("=" * 60)
    print("Late Fusion Training")
    print("=" * 60)
    
    # Load protocol file
    print("\nLoading protocol file...")
    df = load_protocol_file(PROTOCOL_FILE, LABEL_MAP)
    print(f"Total samples: {len(df)}")
    
    # Train-validation split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    # Create datasets for both modalities
    print("\nCreating datasets...")
    train_mel_dataset = MelSpoofDataset(train_df, CACHE_DIR)
    val_mel_dataset = MelSpoofDataset(val_df, CACHE_DIR)
    
    train_mfcc_dataset = MFCCSpoofDataset(train_df, MFCC_CACHE_DIR)
    val_mfcc_dataset = MFCCSpoofDataset(val_df, MFCC_CACHE_DIR)
    
    # Create data loaders
    train_mel_loader = DataLoader(train_mel_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_mel_loader = DataLoader(val_mel_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    train_mfcc_loader = DataLoader(train_mfcc_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_mfcc_loader = DataLoader(val_mfcc_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Create two separate models
    print("\nInitializing models...")
    model_mel = LateFusionBiLSTM(input_size=MEL_INPUT_SIZE, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model_mel = nn.DataParallel(model_mel)
    model_mel.to(DEVICE)
    
    model_mfcc = LateFusionBiLSTM(input_size=MFCC_INPUT_SIZE, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model_mfcc = nn.DataParallel(model_mfcc)
    model_mfcc.to(DEVICE)
    
    print(f"Mel model parameters: {count_parameters(model_mel)[0]:,}")
    print(f"MFCC model parameters: {count_parameters(model_mfcc)[0]:,}")
    
    # Loss and optimizers
    criterion = nn.BCELoss()
    optimizer_mel = optim.Adam(model_mel.parameters(), lr=LEARNING_RATE)
    optimizer_mfcc = optim.Adam(model_mfcc.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    print("\nStarting training...")
    best_val_acc = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        
        # Train both models
        mel_loss, mel_acc, mfcc_loss, mfcc_acc = train_late_fusion_epoch(
            model_mel, model_mfcc, train_mel_loader, train_mfcc_loader,
            optimizer_mel, optimizer_mfcc, criterion, DEVICE
        )
        
        print(f"Mel - Train Loss: {mel_loss:.4f}, Train Acc: {mel_acc:.4f}")
        print(f"MFCC - Train Loss: {mfcc_loss:.4f}, Train Acc: {mfcc_acc:.4f}")
        
        # Validate with fusion
        val_loss, val_acc = evaluate_late_fusion(
            model_mel, model_mfcc, val_mel_loader, val_mfcc_loader,
            criterion, DEVICE, fusion_method='average'
        )
        
        print(f"Fused Val Loss: {val_loss:.4f}, Fused Val Acc: {val_acc:.4f}")
        
        # Save best models
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model_mel, optimizer_mel, epoch, val_loss, val_acc, 
                          os.path.join(LATE_FUSION_MODEL_DIR, "mel_best.pth"))
            save_checkpoint(model_mfcc, optimizer_mfcc, epoch, val_loss, val_acc,
                          os.path.join(LATE_FUSION_MODEL_DIR, "mfcc_best.pth"))
            print(f"✓ Best models saved! Val Acc: {val_acc:.4f}")
    
    print("\n" + "=" * 60)
    print(f"Training complete! Best Val Accuracy: {best_val_acc:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
