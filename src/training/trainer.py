"""
Training functions for different fusion strategies
"""

import torch
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Train for one epoch (for Early and Hybrid Fusion)
    
    Args:
        model: PyTorch model
        loader: DataLoader
        optimizer: Optimizer
        criterion: Loss function
        device: Device (cuda/cpu)
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(loader, desc="Train", leave=False):
        # Handle different dataset types
        if len(batch) == 2:  # Early Fusion: (features, labels)
            x, y = batch
            x, y = x.to(device), y.to(device)
            preds = model(x)
            
        elif len(batch) == 3:  # Hybrid Fusion: (mel, mfcc, labels)
            x_mel, x_mfcc, y = batch
            x_mel, x_mfcc, y = x_mel.to(device), x_mfcc.to(device), y.to(device)
            preds = model(x_mel, x_mfcc)
        
        # Backpropagation
        optimizer.zero_grad()
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item() * y.size(0)
        predicted = (preds >= 0.5).float()
        correct += (predicted == y).sum().item()
        total += y.size(0)
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy


def train_late_fusion_epoch(model_mel, model_mfcc, mel_loader, mfcc_loader, 
                            optimizer_mel, optimizer_mfcc, criterion, device):
    """
    Train both models for one epoch (Late Fusion)
    
    Args:
        model_mel: Mel model
        model_mfcc: MFCC model
        mel_loader: Mel DataLoader
        mfcc_loader: MFCC DataLoader
        optimizer_mel: Optimizer for Mel model
        optimizer_mfcc: Optimizer for MFCC model
        criterion: Loss function
        device: Device
        
    Returns:
        tuple: (mel_loss, mel_acc, mfcc_loss, mfcc_acc)
    """
    model_mel.train()
    model_mfcc.train()
    
    # Train Mel model
    mel_total_loss = 0
    mel_correct = 0
    mel_total = 0
    
    for x_mel, y in tqdm(mel_loader, desc="Train Mel", leave=False):
        x_mel, y = x_mel.to(device), y.to(device)
        
        optimizer_mel.zero_grad()
        preds = model_mel(x_mel)
        loss = criterion(preds, y)
        loss.backward()
        optimizer_mel.step()
        
        mel_total_loss += loss.item() * y.size(0)
        predicted = (preds >= 0.5).float()
        mel_correct += (predicted == y).sum().item()
        mel_total += y.size(0)
    
    # Train MFCC model
    mfcc_total_loss = 0
    mfcc_correct = 0
    mfcc_total = 0
    
    for x_mfcc, y in tqdm(mfcc_loader, desc="Train MFCC", leave=False):
        x_mfcc, y = x_mfcc.to(device), y.to(device)
        
        optimizer_mfcc.zero_grad()
        preds = model_mfcc(x_mfcc)
        loss = criterion(preds, y)
        loss.backward()
        optimizer_mfcc.step()
        
        mfcc_total_loss += loss.item() * y.size(0)
        predicted = (preds >= 0.5).float()
        mfcc_correct += (predicted == y).sum().item()
        mfcc_total += y.size(0)
    
    mel_avg_loss = mel_total_loss / mel_total
    mel_acc = mel_correct / mel_total
    mfcc_avg_loss = mfcc_total_loss / mfcc_total
    mfcc_acc = mfcc_correct / mfcc_total
    
    return mel_avg_loss, mel_acc, mfcc_avg_loss, mfcc_acc
