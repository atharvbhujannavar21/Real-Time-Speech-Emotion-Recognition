"""
Setup script for SER project
"""
from setuptools import setup, find_packages

setup(
    name='ser-project',
    version='1.0.0',
    description='Real-Time Noise-Robust Speech Emotion Recognition',
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'torchaudio>=2.0.0',
        'numpy>=1.24.0',
        'librosa>=0.10.0',
        'scipy>=1.10.0',
        'scikit-learn>=1.3.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'pandas>=2.0.0',
        'tqdm>=4.65.0',
        'tensorboard>=2.13.0',
        'soundfile>=0.12.0',
        'noisereduce>=3.0.0',
        'pyaudio>=0.2.13',
        'opencv-python>=4.8.0',
    ],
    python_requires='>=3.8',
)

