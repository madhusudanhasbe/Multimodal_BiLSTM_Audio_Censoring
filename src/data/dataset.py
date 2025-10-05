"""
PyTorch Dataset classes for different fusion strategies
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class EarlyFusionDataset(Dataset):
    """Dataset for Early Fusion - concatenates Mel and MFCC at feature level"""
    
    def __init__(self, df, mel_cache_dir, mfcc_cache_dir):
        """
        Args:
            df (pd.DataFrame): DataFrame with columns 'utt_id' and 'label'
            mel_cache_dir (str): Path to cached Mel spectrogram .npy files
            mfcc_cache_dir (str): Path to cached MFCC .npy files
        """
        self.df = df.reset_index(drop=True)
        self.mel_cache_dir = mel_cache_dir
        self.mfcc_cache_dir = mfcc_cache_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utt_id = row['utt_id']
        
        # Load Mel spectrogram
        mel_path = os.path.join(self.mel_cache_dir, utt_id + ".npy")
        mel = np.load(mel_path)
        
        # Load MFCC features
        mfcc_path = os.path.join(self.mfcc_cache_dir, utt_id + ".npy")
        mfcc = np.load(mfcc_path)
        
        # Concatenate features (early fusion)
        combined_features = np.concatenate((mel, mfcc), axis=0)
        
        # Convert to tensor (transpose for time-first format)
        feature_tensor = torch.tensor(combined_features.T, dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return feature_tensor, label


class MelSpoofDataset(Dataset):
    """Dataset for Mel spectrogram only (for late fusion)"""
    
    def __init__(self, df, cache_dir):
        """
        Args:
            df (pd.DataFrame): DataFrame with columns 'utt_id' and 'label'
            cache_dir (str): Path to cached Mel spectrogram .npy files
        """
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utt_id = row['utt_id']
        
        mel_path = os.path.join(self.cache_dir, utt_id + ".npy")
        mel = np.load(mel_path)
        
        mel_tensor = torch.tensor(mel.T, dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return mel_tensor, label


class MFCCSpoofDataset(Dataset):
    """Dataset for MFCC only (for late fusion)"""
    
    def __init__(self, df, cache_dir):
        """
        Args:
            df (pd.DataFrame): DataFrame with columns 'utt_id' and 'label'
            cache_dir (str): Path to cached MFCC .npy files
        """
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utt_id = row['utt_id']
        
        mfcc_path = os.path.join(self.cache_dir, utt_id + ".npy")
        mfcc = np.load(mfcc_path)
        
        mfcc_tensor = torch.tensor(mfcc.T, dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return mfcc_tensor, label


class HybridSpoofDataset(Dataset):
    """Dataset for Hybrid Fusion - returns both modalities separately"""
    
    def __init__(self, df, mel_cache_dir, mfcc_cache_dir):
        """
        Args:
            df (pd.DataFrame): DataFrame with columns 'utt_id' and 'label'
            mel_cache_dir (str): Path to cached Mel spectrogram .npy files
            mfcc_cache_dir (str): Path to cached MFCC .npy files
        """
        self.df = df.reset_index(drop=True)
        self.mel_cache_dir = mel_cache_dir
        self.mfcc_cache_dir = mfcc_cache_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utt_id = row['utt_id']
        
        # Load Mel spectrogram
        mel_path = os.path.join(self.mel_cache_dir, utt_id + ".npy")
        mel = np.load(mel_path)
        mel_tensor = torch.tensor(mel.T, dtype=torch.float32)
        
        # Load MFCC
        mfcc_path = os.path.join(self.mfcc_cache_dir, utt_id + ".npy")
        mfcc = np.load(mfcc_path)
        mfcc_tensor = torch.tensor(mfcc.T, dtype=torch.float32)
        
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        # Return both modalities separately
        return mel_tensor, mfcc_tensor, label
