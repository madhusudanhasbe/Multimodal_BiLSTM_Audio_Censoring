"""
Evaluation script for trained models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.config import *
from src.data.preprocessing import load_protocol_file
from src.data.dataset import EarlyFusionDataset, MelSpoofDataset, MFCCSpoofDataset, HybridSpoofDataset
from src.models.early_fusion import EarlyFusionBiLSTM
from src.models.late_fusion import LateFusionBiLSTM
from src.models.hybrid_fusion import HybridFusionBiLSTM
from src.training.evaluator import evaluate, evaluate_late_fusion


def evaluate_early_fusion(checkpoint_path):
    """Evaluate early fusion model"""
    print("Evaluating Early Fusion Model...")
    
    # Load data
    df = load_protocol_file(PROTOCOL_FILE, LABEL_MAP)
    _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    val_dataset = EarlyFusionDataset(val_df, CACHE_DIR, MFCC_CACHE_DIR)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Load model
    model = EarlyFusionBiLSTM(input_size=EARLY_FUSION_INPUT_SIZE, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model = nn.DataParallel(model)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE)['model_state_dict'])
    model.to(DEVICE)
    
    # Evaluate
    criterion = nn.BCELoss()
    val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
    
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")


def evaluate_late_fusion_models(mel_checkpoint, mfcc_checkpoint):
    """Evaluate late fusion models"""
    print("Evaluating Late Fusion Models...")
    
    # Load data
    df = load_protocol_file(PROTOCOL_FILE, LABEL_MAP)
    _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    val_mel_dataset = MelSpoofDataset(val_df, CACHE_DIR)
    val_mfcc_dataset = MFCCSpoofDataset(val_df, MFCC_CACHE_DIR)
    
    val_mel_loader = DataLoader(val_mel_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    val_mfcc_loader = DataLoader(val_mfcc_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Load models
    model_mel = LateFusionBiLSTM(input_size=MEL_INPUT_SIZE, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model_mel = nn.DataParallel(model_mel)
    model_mel.load_state_dict(torch.load(mel_checkpoint, map_location=DEVICE)['model_state_dict'])
    model_mel.to(DEVICE)
    
    model_mfcc = LateFusionBiLSTM(input_size=MFCC_INPUT_SIZE, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model_mfcc = nn.DataParallel(model_mfcc)
    model_mfcc.load_state_dict(torch.load(mfcc_checkpoint, map_location=DEVICE)['model_state_dict'])
    model_mfcc.to(DEVICE)
    
    # Evaluate
    criterion = nn.BCELoss()
    val_loss, val_acc = evaluate_late_fusion(model_mel, model_mfcc, val_mel_loader, val_mfcc_loader, criterion, DEVICE)
    
    print(f"Fused Validation Loss: {val_loss:.4f}")
    print(f"Fused Validation Accuracy: {val_acc:.4f}")


def evaluate_hybrid_fusion(checkpoint_path):
    """Evaluate hybrid fusion model"""
    print("Evaluating Hybrid Fusion Model...")
    
    # Load data
    df = load_protocol_file(PROTOCOL_FILE, LABEL_MAP)
    _, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    val_dataset = HybridSpoofDataset(val_df, CACHE_DIR, MFCC_CACHE_DIR)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Load model
    model = HybridFusionBiLSTM(mel_input_size=HYBRID_MEL_INPUT_SIZE, mfcc_input_size=HYBRID_MFCC_INPUT_SIZE,
                               hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model = nn.DataParallel(model)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE)['model_state_dict'])
    model.to(DEVICE)
    
    # Evaluate
    criterion = nn.BCELoss()
    val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
    
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument('--fusion', type=str, required=True, choices=['early', 'late', 'hybrid'],
                       help='Fusion strategy')
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--mel_checkpoint', type=str, help='Path to Mel model checkpoint (for late fusion)')
    parser.add_argument('--mfcc_checkpoint', type=str, help='Path to MFCC model checkpoint (for late fusion)')
    
    args = parser.parse_args()
    
    if args.fusion == 'early':
        evaluate_early_fusion(args.checkpoint)
    elif args.fusion == 'late':
        evaluate_late_fusion_models(args.mel_checkpoint, args.mfcc_checkpoint)
    elif args.fusion == 'hybrid':
        evaluate_hybrid_fusion(args.checkpoint)


if __name__ == "__main__":
    main()
