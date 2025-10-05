"""
Early Fusion BiLSTM Model
Concatenates Mel and MFCC features at input level
"""

import torch
import torch.nn as nn


class EarlyFusionBiLSTM(nn.Module):
    """
    BiLSTM model for early fusion strategy
    Input: Concatenated Mel + MFCC features
    """
    
    def __init__(self, input_size=104, hidden_size=64, dropout=0.3):
        """
        Args:
            input_size (int): Combined feature dimension (N_MELS + N_MFCC)
            hidden_size (int): LSTM hidden size
            dropout (float): Dropout rate
        """
        super(EarlyFusionBiLSTM, self).__init__()
        
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.dropout1 = nn.Dropout(dropout)
        
        self.lstm2 = nn.LSTM(
            input_size=hidden_size * 2,  # Bidirectional output
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.dropout2 = nn.Dropout(dropout)
        
        self.fc = nn.Linear(hidden_size * 2, 1)  # Binary classification
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (Tensor): Input tensor of shape (batch_size, time_steps, input_size)
            
        Returns:
            Tensor: Output predictions of shape (batch_size,)
        """
        # First LSTM layer
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        
        # Second LSTM layer
        out, (hn, _) = self.lstm2(out)
        
        # Use final hidden state from both directions
        # hn shape: (num_layers * num_directions, batch, hidden_size)
        hn = hn.transpose(0, 1).contiguous().view(x.size(0), -1)
        
        # Dropout and fully connected layer
        out = self.dropout2(hn)
        out = self.fc(out)
        out = torch.sigmoid(out)
        
        return out.view(-1)
