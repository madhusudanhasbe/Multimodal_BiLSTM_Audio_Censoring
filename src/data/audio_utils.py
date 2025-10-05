"""
Audio loading utilities
"""

import numpy as np
import audioread


def load_audio_force_audioread(file_path, sr=16000):
    """
    Load audio using audioread library as a fallback for problematic files
    
    Args:
        file_path (str): Path to audio file
        sr (int): Target sample rate
        
    Returns:
        np.ndarray: Audio waveform or None if error
    """
    try:
        with audioread.audio_open(file_path) as f:
            audio = []
            for buf in f:
                audio.append(np.frombuffer(buf, dtype=np.int16))
            
            y = np.hstack(audio).astype(np.float32)
            y /= 32768.0  # Convert int16 to float
            
            # Resample if needed
            if f.samplerate != sr:
                try:
                    import resampy
                    y = resampy.resample(y, f.samplerate, sr)
                except ImportError:
                    print("Warning: resampy not installed, skipping resampling")
            
            return y
            
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None
