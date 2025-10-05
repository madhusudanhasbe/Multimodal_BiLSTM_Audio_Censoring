"""
Feature extraction functions for Mel spectrogram and MFCC
"""

import numpy as np
import librosa


def extract_mel_spectrogram(waveform, sr=16000, n_mels=64, n_fft=512, 
                           hop_length=160, max_len=400):
    """
    Extract and normalize Mel spectrogram features
    
    Args:
        waveform (np.ndarray): Audio waveform
        sr (int): Sample rate
        n_mels (int): Number of Mel filterbank bins
        n_fft (int): FFT window size
        hop_length (int): Hop length for STFT
        max_len (int): Maximum time steps (pad/truncate)
        
    Returns:
        np.ndarray: Normalized Mel spectrogram of shape (n_mels, max_len)
    """
    # Extract Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform, 
        sr=sr, 
        n_fft=n_fft, 
        hop_length=hop_length, 
        n_mels=n_mels
    )
    
    # Convert to log scale
    log_mel_spec = librosa.power_to_db(mel_spec)
    
    # Normalize
    mean = np.mean(log_mel_spec)
    std = np.std(log_mel_spec)
    norm_mel = (log_mel_spec - mean) / (std + 1e-8)
    
    # Pad or truncate to fixed length
    if norm_mel.shape[1] > max_len:
        norm_mel = norm_mel[:, :max_len]
    else:
        pad_width = max_len - norm_mel.shape[1]
        norm_mel = np.pad(norm_mel, ((0, 0), (0, pad_width)), mode='constant')
    
    return norm_mel.astype(np.float32)


def extract_mfcc(waveform, sr=16000, n_mfcc=40, max_len=400):
    """
    Extract and normalize MFCC features
    
    Args:
        waveform (np.ndarray): Audio waveform
        sr (int): Sample rate
        n_mfcc (int): Number of MFCC coefficients
        max_len (int): Maximum time steps (pad/truncate)
        
    Returns:
        np.ndarray: Normalized MFCC of shape (n_mfcc, max_len)
    """
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=n_mfcc)
    
    # Normalize
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
    
    # Pad or truncate to fixed length
    if mfcc.shape[1] > max_len:
        mfcc = mfcc[:, :max_len]
    else:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
    
    return mfcc.astype(np.float32)
