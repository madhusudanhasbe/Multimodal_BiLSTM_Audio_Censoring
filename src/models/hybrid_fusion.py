"""
Hybrid Fusion BiLSTM Model
Separate branches for each modality, fuse at intermediate hidden state level
"""

import torch
import torch.nn as nn


class HybridFusionBiLSTM(nn.Module):
    """
    Hybrid fusion with separate LSTM branches and intermediate fusion
    """
    
    def __init__(self, mel_input_size=64, mfcc_input_size=40, 
                 hidden_size=64, dropout=0.3):
        """
        Args:
            mel_input_size (int): Mel spectrogram feature dimension
            mfcc_input_size (int): MFCC feature dimension
            hidden_size (int): LSTM hidden size
            dropout (float): Dropout rate
        """
        super(HybridFusionBiLSTM, self).__init__()
        
        # Mel branch
        self.mel_lstm1 = nn.LSTM(
            input_size=mel_input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.mel_dropout1 = nn.Dropout(dropout)
        
        self.mel_lstm2 = nn.LSTM(
            input_size=hidden_size * 2,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        
        # MFCC branch
        self.mfcc_lstm1 = nn.LSTM(
            input_size=mfcc_input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        self.mfcc_dropout1 = nn.Dropout(dropout)
        
        self.mfcc_lstm2 = nn.LSTM(
            input_size=hidden_size * 2,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )
        
        # Fusion layers (after concatenating hidden states)
        self.fusion_dropout = nn.Dropout(dropout)
        self.fusion_fc = nn.Linear(hidden_size * 4, hidden_size * 2)  # 128*2 -> 128
        self.fusion_relu = nn.ReLU()
        self.output_fc = nn.Linear(hidden_size * 2, 1)
    
    def forward(self, x_mel, x_mfcc):
        """
        Forward pass with two separate inputs
        
        Args:
            x_mel (Tensor): Mel input of shape (batch_size, time_steps, mel_input_size)
            x_mfcc (Tensor): MFCC input of shape (batch_size, time_steps, mfcc_input_size)
            
        Returns:
            Tensor: Output predictions of shape (batch_size,)
        """
        # Process Mel branch
        mel_out, _ = self.mel_lstm1(x_mel)
        mel_out = self.mel_dropout1(mel_out)
        mel_out, (mel_hn, _) = self.mel_lstm2(mel_out)
        
        # Extract final hidden state (both directions)
        mel_hn = mel_hn.transpose(0, 1).contiguous().view(x_mel.size(0), -1)
        
        # Process MFCC branch
        mfcc_out, _ = self.mfcc_lstm1(x_mfcc)
        mfcc_out = self.mfcc_dropout1(mfcc_out)
        mfcc_out, (mfcc_hn, _) = self.mfcc_lstm2(mfcc_out)
        
        # Extract final hidden state (both directions)
        mfcc_hn = mfcc_hn.transpose(0, 1).contiguous().view(x_mfcc.size(0), -1)
        
        # HYBRID FUSION: Concatenate hidden states from both branches
        fused = torch.cat([mel_hn, mfcc_hn], dim=1)  # Shape: (batch, 256)
        
        # Final fusion layers
        fused = self.fusion_dropout(fused)
        fused = self.fusion_fc(fused)
        fused = self.fusion_relu(fused)
        out = self.output_fc(fused)
        out = torch.sigmoid(out)
        
        return out.view(-1)
