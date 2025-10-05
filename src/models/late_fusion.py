"""
Late Fusion BiLSTM Models
Separate models for each modality, fuse at decision level
"""

import torch
import torch.nn as nn


class LateFusionBiLSTM(nn.Module):
    """
    Single BiLSTM model for one modality (used in late fusion)
    Two instances are trained separately for Mel and MFCC
    """
    
    def __init__(self, input_size, hidden_size=64, dropout=0.3):
        """
        Args:
            input_size (int): Feature dimension (N_MELS or N_MFCC)
            hidden_size (int): LSTM hidden size
            dropout (float): Dropout rate
        """
        super(LateFusionBiLSTM, self).__init__()
        
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout)
        
        self.lstm2 = nn.LSTM(
            input_size=hidden_size * 2,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.dropout2 = nn.Dropout(dropout)
        
        self.fc = nn.Linear(hidden_size * 2, 1)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (Tensor): Input tensor of shape (batch_size, time_steps, input_size)
            
        Returns:
            Tensor: Output predictions of shape (batch_size,)
        """
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        
        out, (hn, _) = self.lstm2(out)
        hn = hn.transpose(0, 1).contiguous().view(x.size(0), -1)
        
        out = self.dropout2(hn)
        out = self.fc(out)
        out = torch.sigmoid(out)
        
        return out.view(-1)


def fuse_predictions(pred_mel, pred_mfcc, method='average', weights=None):
    """
    Fuse predictions from two models
    
    Args:
        pred_mel (Tensor): Predictions from Mel model
        pred_mfcc (Tensor): Predictions from MFCC model
        method (str): Fusion method - 'average', 'weighted', 'max'
        weights (tuple): Weights for weighted fusion (w_mel, w_mfcc)
        
    Returns:
        Tensor: Fused predictions
    """
    if method == 'average':
        return (pred_mel + pred_mfcc) / 2.0
    
    elif method == 'weighted':
        if weights is None:
            weights = (0.5, 0.5)
        w_mel, w_mfcc = weights
        return w_mel * pred_mel + w_mfcc * pred_mfcc
    
    elif method == 'max':
        return torch.max(pred_mel, pred_mfcc)
    
    else:
        raise ValueError(f"Unknown fusion method: {method}")
