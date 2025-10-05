"""
Evaluation functions for different fusion strategies
"""

import torch
from tqdm import tqdm


def evaluate(model, loader, criterion, device):
    """
    Evaluate model (for Early and Hybrid Fusion)
    
    Args:
        model: PyTorch model
        loader: DataLoader
        criterion: Loss function
        device: Device
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            # Handle different dataset types
            if len(batch) == 2:  # Early Fusion
                x, y = batch
                x, y = x.to(device), y.to(device)
                preds = model(x)
                
            elif len(batch) == 3:  # Hybrid Fusion
                x_mel, x_mfcc, y = batch
                x_mel, x_mfcc, y = x_mel.to(device), x_mfcc.to(device), y.to(device)
                preds = model(x_mel, x_mfcc)
            
            # Metrics
            loss = criterion(preds, y)
            total_loss += loss.item() * y.size(0)
            predicted = (preds >= 0.5).float()
            correct += (predicted == y).sum().item()
            total += y.size(0)
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate_late_fusion(model_mel, model_mfcc, mel_loader, mfcc_loader, 
                        criterion, device, fusion_method='average'):
    """
    Evaluate with late fusion (fuse predictions at decision level)
    
    Args:
        model_mel: Mel model
        model_mfcc: MFCC model
        mel_loader: Mel DataLoader
        mfcc_loader: MFCC DataLoader
        criterion: Loss function
        device: Device
        fusion_method: How to fuse predictions ('average', 'max', etc.)
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    model_mel.eval()
    model_mfcc.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        # Iterate through both loaders simultaneously
        for (x_mel, y_mel), (x_mfcc, y_mfcc) in tqdm(
            zip(mel_loader, mfcc_loader), 
            desc="Val (Late Fusion)", 
            leave=False,
            total=len(mel_loader)
        ):
            x_mel, y_mel = x_mel.to(device), y_mel.to(device)
            x_mfcc, y_mfcc = x_mfcc.to(device), y_mfcc.to(device)
            
            # Get predictions from both models
            preds_mel = model_mel(x_mel)
            preds_mfcc = model_mfcc(x_mfcc)
            
            # LATE FUSION: Combine predictions
            if fusion_method == 'average':
                preds_fused = (preds_mel + preds_mfcc) / 2.0
            elif fusion_method == 'max':
                preds_fused = torch.max(preds_mel, preds_mfcc)
            else:
                preds_fused = (preds_mel + preds_mfcc) / 2.0
            
            # Metrics
            loss = criterion(preds_fused, y_mel)
            total_loss += loss.item() * y_mel.size(0)
            predicted = (preds_fused >= 0.5).float()
            correct += (predicted == y_mel).sum().item()
            total += y_mel.size(0)
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy
