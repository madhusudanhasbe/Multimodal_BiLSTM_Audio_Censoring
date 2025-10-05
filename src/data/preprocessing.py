"""
Data preprocessing and caching utilities
"""

import os
import numpy as np
import pandas as pd
from multiprocessing import Pool
from tqdm import tqdm
from .audio_utils import load_audio_force_audioread
from .feature_extraction import extract_mel_spectrogram, extract_mfcc


def load_protocol_file(protocol_path, label_map={'bonafide': 0, 'spoof': 1}):
    """
    Load ASVspoof protocol file
    
    Args:
        protocol_path (str): Path to protocol file
        label_map (dict): Mapping from label strings to numeric values
        
    Returns:
        pd.DataFrame: DataFrame with columns 'utt_id' and 'label'
    """
    df = pd.read_csv(
        protocol_path, 
        sep=' ', 
        header=None,
        names=['speaker_id', 'utt_id', 'env_label', 'attack_type', 'key']
    )
    
    # Map labels
    df['label'] = df['key'].map(label_map)
    
    return df[['utt_id', 'label']]


def process_single_utterance(args):
    """
    Process a single utterance and cache Mel and MFCC features
    
    Args:
        args (tuple): (row, data_dir, mel_cache_dir, mfcc_cache_dir, sr, n_mels, n_mfcc, max_len)
        
    Returns:
        bool: True if successful, False otherwise
    """
    row, data_dir, mel_cache_dir, mfcc_cache_dir, sr, n_mels, n_mfcc, max_len = args
    
    utt_id = row['utt_id']
    mel_path = os.path.join(mel_cache_dir, utt_id + ".npy")
    mfcc_path = os.path.join(mfcc_cache_dir, utt_id + ".npy")
    
    # Skip if both already cached
    if os.path.exists(mel_path) and os.path.exists(mfcc_path):
        return True
    
    # Load audio
    file_path = os.path.join(data_dir, utt_id + ".flac")
    waveform = load_audio_force_audioread(file_path, sr=sr)
    
    if waveform is None or len(waveform) == 0 or np.all(waveform == 0):
        return False
    
    try:
        # Extract and save Mel spectrogram
        if not os.path.exists(mel_path):
            mel = extract_mel_spectrogram(waveform, sr=sr, n_mels=n_mels, max_len=max_len)
            np.save(mel_path, mel)
        
        # Extract and save MFCC
        if not os.path.exists(mfcc_path):
            mfcc = extract_mfcc(waveform, sr=sr, n_mfcc=n_mfcc, max_len=max_len)
            np.save(mfcc_path, mfcc)
        
        return True
        
    except Exception as e:
        print(f"Error processing {utt_id}: {e}")
        return False


def cache_features(df, data_dir, mel_cache_dir, mfcc_cache_dir, 
                  sr=16000, n_mels=64, n_mfcc=40, max_len=400, num_workers=8):
    """
    Cache Mel spectrogram and MFCC features for entire dataset using multiprocessing
    
    Args:
        df (pd.DataFrame): DataFrame with 'utt_id' column
        data_dir (str): Directory containing audio files
        mel_cache_dir (str): Directory to save Mel spectrograms
        mfcc_cache_dir (str): Directory to save MFCCs
        sr (int): Sample rate
        n_mels (int): Number of Mel bins
        n_mfcc (int): Number of MFCC coefficients
        max_len (int): Maximum time steps
        num_workers (int): Number of parallel workers
    """
    os.makedirs(mel_cache_dir, exist_ok=True)
    os.makedirs(mfcc_cache_dir, exist_ok=True)
    
    # Prepare arguments for multiprocessing
    args_list = [
        (row, data_dir, mel_cache_dir, mfcc_cache_dir, sr, n_mels, n_mfcc, max_len)
        for _, row in df.iterrows()
    ]
    
    # Process with multiprocessing
    with Pool(num_workers) as pool:
        results = list(tqdm(
            pool.imap(process_single_utterance, args_list),
            total=len(args_list),
            desc="Caching features"
        ))
    
    success_count = sum(results)
    print(f"Successfully cached {success_count}/{len(df)} utterances")
    
    # Filter dataframe to only include successfully processed utterances
    df_filtered = df.iloc[[i for i, r in enumerate(results) if r]].reset_index(drop=True)
    
    return df_filtered
