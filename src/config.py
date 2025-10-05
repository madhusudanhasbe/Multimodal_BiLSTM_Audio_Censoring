"""
Configuration file for Multimodal Audio Spoofing Detection
Contains all constants, hyperparameters, and paths
"""

import os
import torch

# ==================== AUDIO PARAMETERS ====================
SR = 16000                    # Sample rate
N_MELS = 64                   # Number of Mel filterbank bins
N_MFCC = 40                   # Number of MFCC coefficients
MAX_LEN = 400                 # Maximum audio frame length (time steps)
N_FFT = 512                   # FFT window size
HOP_LENGTH = 160              # Hop length for STFT

# ==================== TRAINING PARAMETERS ====================
BATCH_SIZE = 16               # Batch size for training
EPOCHS = 50                   # Number of training epochs
LEARNING_RATE = 1e-4          # Learning rate for Adam optimizer
NUM_WORKERS = 4               # Number of data loader workers

# ==================== MODEL PARAMETERS ====================
HIDDEN_SIZE = 64              # LSTM hidden size
DROPOUT = 0.3                 # Dropout rate

# ==================== PATHS ====================
# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_BASE_DIR = os.path.join(BASE_DIR, "data")
MODEL_BASE_DIR = os.path.join(BASE_DIR, "models")
RESULTS_BASE_DIR = os.path.join(BASE_DIR, "results")

# Data paths
DATA_DIR = os.path.join(DATA_BASE_DIR, "ASVspoof2019_PA_train", "flac")
PROTOCOL_FILE = os.path.join(DATA_BASE_DIR, "ASVspoof2019.PA.cm.train.trn.txt")

# Cache directories
CACHE_DIR = os.path.join(DATA_BASE_DIR, "cache")
MFCC_CACHE_DIR = os.path.join(DATA_BASE_DIR, "mfcc_cache")

# Model checkpoint directories
MODEL_DIR = os.path.join(MODEL_BASE_DIR, "checkpoints")
EARLY_FUSION_MODEL_DIR = os.path.join(MODEL_DIR, "early_fusion")
LATE_FUSION_MODEL_DIR = os.path.join(MODEL_DIR, "late_fusion")
HYBRID_FUSION_MODEL_DIR = os.path.join(MODEL_DIR, "hybrid_fusion")

# Results directories
EARLY_FUSION_RESULTS_DIR = os.path.join(RESULTS_BASE_DIR, "early_fusion")
LATE_FUSION_RESULTS_DIR = os.path.join(RESULTS_BASE_DIR, "late_fusion")
HYBRID_FUSION_RESULTS_DIR = os.path.join(RESULTS_BASE_DIR, "hybrid_fusion")

# ==================== CREATE DIRECTORIES ====================
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MFCC_CACHE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EARLY_FUSION_MODEL_DIR, exist_ok=True)
os.makedirs(LATE_FUSION_MODEL_DIR, exist_ok=True)
os.makedirs(HYBRID_FUSION_MODEL_DIR, exist_ok=True)
os.makedirs(EARLY_FUSION_RESULTS_DIR, exist_ok=True)
os.makedirs(LATE_FUSION_RESULTS_DIR, exist_ok=True)
os.makedirs(HYBRID_FUSION_RESULTS_DIR, exist_ok=True)

# ==================== DEVICE CONFIGURATION ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ==================== LABELS ====================
LABEL_MAP = {
    'bonafide': 0.0,
    'spoof': 1.0
}

# ==================== FUSION CONFIGURATIONS ====================
FUSION_TYPES = ['early', 'late', 'hybrid']

# Early Fusion
EARLY_FUSION_INPUT_SIZE = N_MELS + N_MFCC  # 64 + 40 = 104

# Late Fusion - Separate models
MEL_INPUT_SIZE = N_MELS
MFCC_INPUT_SIZE = N_MFCC

# Hybrid Fusion
HYBRID_MEL_INPUT_SIZE = N_MELS
HYBRID_MFCC_INPUT_SIZE = N_MFCC
HYBRID_FUSION_DIM = 256  # Concatenated hidden states

# ==================== LOGGING ====================
LOG_INTERVAL = 100           # Log every N batches
SAVE_INTERVAL = 5            # Save checkpoint every N epochs

# ==================== EVALUATION ====================
THRESHOLD = 0.5              # Classification threshold

# ==================== MULTIPROCESSING ====================
MP_CONTEXT = 'spawn'         # Multiprocessing context for data loading