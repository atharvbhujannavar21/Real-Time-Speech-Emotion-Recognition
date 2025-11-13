"""
Dataset loaders for RAVDESS, IEMOCAP, and MSP-Podcast
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import librosa
from pathlib import Path

from .audio_processing import AudioProcessor
from .denoising import NoiseGenerator
from .augmentation import SpecAugment


# Emotion mappings for different datasets
EMOTION_MAPPING = {
    'tess': {
        'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3,
        'fearful': 4, 'disgust': 5, 'surprised': 6
    },
    'cremad': {
        'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3,
        'fearful': 4, 'disgust': 5
    },
    'iemocap': {
        'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3,
        'excited': 4, 'fearful': 5, 'disgust': 6, 'surprised': 7, 'frustrated': 8
    },
    'msp_podcast': {
        'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3,
        'fearful': 4, 'disgust': 5, 'surprised': 6, 'contempt': 7, 'other': 8
    }
}


class SERDataset(Dataset):
    """Speech Emotion Recognition Dataset"""
    
    def __init__(
        self,
        data_path: str,
        dataset_name: str = 'ravdess',
        emotions: Optional[List[str]] = None,
        sample_rate: int = 16000,
        max_length: Optional[int] = None,
        augment: bool = False,
        add_noise: bool = False,
        snr_levels: Optional[List[float]] = None,
        noise_types: Optional[List[str]] = None
    ):
        self.data_path = data_path
        self.dataset_name = dataset_name
        self.sample_rate = sample_rate
        self.max_length = max_length or sample_rate * 4  # 4 seconds default
        self.augment = augment
        self.add_noise = add_noise
        self.snr_levels = snr_levels or [0, 5, 10, 15, 20]
        self.noise_types = noise_types or ['white', 'pink', 'brown', 'babble']
        
        self.audio_processor = AudioProcessor(sample_rate=sample_rate)
        self.spec_augment = SpecAugment() if augment else None
        self.noise_generator = NoiseGenerator()
        
        # Load dataset
        if dataset_name == 'tess':
            self.samples = load_tess(data_path, emotions)
        elif dataset_name == 'cremad':
            self.samples = load_cremad(data_path, emotions)
        elif dataset_name == 'iemocap':
            self.samples = load_iemocap(data_path, emotions)
        elif dataset_name == 'msp_podcast':
            self.samples = load_msp_podcast(data_path, emotions)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}. Supported: tess, cremad, iemocap, msp_podcast")
        
        self.emotion_mapping = EMOTION_MAPPING[dataset_name]
        self.num_classes = len(self.emotion_mapping)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        file_path = sample['file_path']
        emotion = sample['emotion']
        emotion_id = self.emotion_mapping.get(emotion, 0)
        
        # Load audio
        audio = self.audio_processor.load_audio(file_path)
        audio = self.audio_processor.normalize_audio(audio)
        audio = self.audio_processor.pad_or_truncate(audio, self.max_length)
        
        # Add noise if training
        if self.add_noise and self.augment:
            snr = np.random.choice(self.snr_levels)
            noise_type = np.random.choice(self.noise_types)
            noise = self._generate_noise(len(audio), noise_type)
            audio = self.audio_processor.add_noise(audio, noise, snr)
        
        # Extract mel spectrogram
        mel_spec = self.audio_processor.extract_mel_spectrogram(audio)
        
        # Convert to tensor
        mel_spec_tensor = torch.FloatTensor(mel_spec)
        
        # Apply SpecAugment if training
        if self.augment and self.spec_augment is not None:
            mel_spec_tensor = self.spec_augment(mel_spec_tensor)
        
        return {
            'spectrogram': mel_spec_tensor,
            'emotion': torch.LongTensor([emotion_id])[0],
            'emotion_label': emotion,
            'file_path': file_path
        }
    
    def _generate_noise(self, length: int, noise_type: str) -> np.ndarray:
        """Generate noise of specified type"""
        if noise_type == 'white':
            return self.noise_generator.white_noise(length)
        elif noise_type == 'pink':
            return self.noise_generator.pink_noise(length)
        elif noise_type == 'brown':
            return self.noise_generator.brown_noise(length)
        elif noise_type == 'babble':
            return self.noise_generator.babble_noise(length)
        else:
            return self.noise_generator.white_noise(length)


def load_tess(data_path: str, emotions: Optional[List[str]] = None) -> List[Dict]:
    """Load TESS (Toronto Emotional Speech Set) dataset
    
    TESS filename format: Actor_Emotion_Statement.wav
    Example: OAF_angry_01.wav, YAF_happy_02.wav
    """
    samples = []
    data_dir = Path(data_path)
    
    if not data_dir.exists():
        print(f"Warning: TESS data path {data_path} does not exist. Returning empty dataset.")
        return samples
    
    # TESS structure: files directly in directory
    # Filename format: Actor_Emotion_Statement.wav
    # Actors: OAF (older female), YAF (younger female)
    # Emotions: angry, disgust, fear, happy, neutral, pleasant_surprise, sad
    
    emotion_map = {
        'angry': 'angry',
        'disgust': 'disgust',
        'fear': 'fearful',
        'happy': 'happy',
        'neutral': 'neutral',
        'pleasant_surprise': 'surprised',
        'sad': 'sad'
    }
    
    # Look for .wav files in the directory
    audio_files = list(data_dir.glob("*.wav"))
    
    if not audio_files:
        print(f"No .wav files found in {data_path}")
        return samples
    
    for audio_file in audio_files:
        filename = audio_file.stem.upper()  # Convert to uppercase
        parts = filename.split('_')
        
        if len(parts) >= 2:
            # Extract emotion (second part)
            emotion_key = parts[1].lower()
            emotion = emotion_map.get(emotion_key, None)
            
            if emotion is None:
                continue
            
            # Extract actor (first part)
            actor = parts[0]
            
            if emotions is None or emotion in emotions:
                samples.append({
                    'file_path': str(audio_file),
                    'emotion': emotion,
                    'actor': actor
                })
    
    print(f"Loaded {len(samples)} samples from TESS dataset")
    return samples


def load_cremad(data_path: str, emotions: Optional[List[str]] = None) -> List[Dict]:
    """Load CREMA-D dataset
    
    CREMA-D filename format: ActorID_Emotion_Statement_Intensity.wav
    Example: 1001_ANG_HAP_XX.wav (Actor 1001, Angry, Statement HAP, Intensity XX)
    """
    samples = []
    data_dir = Path(data_path)
    
    if not data_dir.exists():
        print(f"Warning: CREMA-D data path {data_path} does not exist. Returning empty dataset.")
        return samples
    
    # CREMA-D structure: files directly in directory or in subdirectories
    # Filename format: ActorID_Emotion_Statement_Intensity.wav
    emotion_map = {
        'ANG': 'angry',
        'DIS': 'disgust',
        'FEA': 'fearful',
        'HAP': 'happy',
        'NEU': 'neutral',
        'SAD': 'sad'
    }
    
    # Look for .wav files in the directory
    audio_files = list(data_dir.rglob("*.wav"))
    
    if not audio_files:
        print(f"No .wav files found in {data_path}")
        return samples
    
    for audio_file in audio_files:
        filename = audio_file.stem.upper()  # Convert to uppercase for consistency
        parts = filename.split('_')
        
        if len(parts) >= 2:
            # Extract emotion code (second part)
            emotion_code = parts[1]
            emotion = emotion_map.get(emotion_code, None)
            
            if emotion is None:
                continue
            
            # Extract actor ID (first part)
            actor_id = parts[0]
            
            if emotions is None or emotion in emotions:
                samples.append({
                    'file_path': str(audio_file),
                    'emotion': emotion,
                    'actor': actor_id,
                    'emotion_code': emotion_code
                })
    
    print(f"Loaded {len(samples)} samples from CREMA-D dataset")
    return samples


def load_iemocap(data_path: str, emotions: Optional[List[str]] = None) -> List[Dict]:
    """Load IEMOCAP dataset"""
    samples = []
    data_dir = Path(data_path)
    
    if not data_dir.exists():
        print(f"Warning: IEMOCAP data path {data_path} does not exist. Returning empty dataset.")
        return samples
    
    # IEMOCAP structure: SessionX/sentences/wav/...
    for session_dir in data_dir.glob("Session*"):
        wav_dir = session_dir / "sentences" / "wav"
        if not wav_dir.exists():
            continue
        
        # Try to load emotion labels from evaluation files
        eval_dir = session_dir / "dialog" / "EmoEvaluation"
        emotion_dict = {}
        
        if eval_dir.exists():
            for eval_file in eval_dir.glob("*.txt"):
                with open(eval_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        if line.startswith('['):
                            parts = line.strip().split('\t')
                            if len(parts) >= 4:
                                utt_id = parts[0]
                                emotion = parts[2]
                                emotion_dict[utt_id] = emotion
        
        # Load audio files
        for audio_file in wav_dir.rglob("*.wav"):
            utt_id = audio_file.stem
            emotion = emotion_dict.get(utt_id, 'neutral')
            
            if emotions is None or emotion in emotions:
                samples.append({
                    'file_path': str(audio_file),
                    'emotion': emotion,
                    'utterance_id': utt_id
                })
    
    return samples


def load_msp_podcast(data_path: str, emotions: Optional[List[str]] = None) -> List[Dict]:
    """Load MSP-Podcast dataset"""
    samples = []
    data_dir = Path(data_path)
    
    if not data_dir.exists():
        print(f"Warning: MSP-Podcast data path {data_path} does not exist. Returning empty dataset.")
        return samples
    
    # MSP-Podcast structure varies, try common patterns
    # Look for CSV file with labels
    label_file = data_dir / "labels.csv"
    
    if label_file.exists():
        df = pd.read_csv(label_file)
        for _, row in df.iterrows():
            file_path = data_dir / row.get('file_path', row.get('path', ''))
            if file_path.exists():
                emotion = row.get('emotion', row.get('Emotion', 'neutral'))
                if emotions is None or emotion in emotions:
                    samples.append({
                        'file_path': str(file_path),
                        'emotion': emotion
                    })
    else:
        # Fallback: scan directory structure
        for audio_file in data_dir.rglob("*.wav"):
            # Try to infer emotion from filename or directory
            emotion = 'neutral'  # Default
            samples.append({
                'file_path': str(audio_file),
                'emotion': emotion
            })
    
    return samples

