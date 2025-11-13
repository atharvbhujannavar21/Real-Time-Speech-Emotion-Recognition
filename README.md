# Real-Time Noise-Robust Speech Emotion Recognition (SER)

A comprehensive deep learning system for real-time Speech Emotion Recognition that is robust to noise conditions, supporting 8-10 emotion categories with explainability features.

## Features

- **Noise Robustness**: RNNoise integration, SpecAugment, and SNR-adaptive filtering
- **Advanced Architecture**: CNN + BiLSTM/GRU for temporal modeling
- **Extended Emotions**: Support for 8-10 emotion categories with intensity variation
- **Real-Time Processing**: Optimized pipeline for live audio inference
- **Explainability**: Attention heatmaps and Grad-CAM visualization
- **Comprehensive Evaluation**: Noise robustness curves across multiple SNR levels (-5dB to +20dB)
- **Model Compression**: Quantization and optimization for edge deployment

## Project Structure

```
FDL/
├── data/                    # Dataset storage
├── models/                  # Saved model checkpoints
├── src/
│   ├── preprocessing/       # Data preprocessing modules
│   ├── models/             # Model architectures
│   ├── training/           # Training scripts
│   ├── evaluation/         # Evaluation and metrics
│   ├── explainability/     # Explainability tools
│   └── inference/          # Real-time inference
├── notebooks/              # Jupyter notebooks for analysis
├── demos/                  # Demo applications
└── utils/                  # Utility functions
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note for Windows users**: If you encounter path length errors with ONNX, see `INSTALL_WINDOWS.md` for solutions. ONNX is optional and only needed for model compression.

3. (Optional) Install additional dependencies for model compression:
```bash
pip install -r requirements-optional.txt
```

## Dataset Setup

Supported datasets:
- **RAVDESS**: Download from https://zenodo.org/record/1188976 (Recommended for beginners)
- **IEMOCAP**: Available from https://sail.usc.edu/iemocap/ (Requires registration)
- **MSP-Podcast**: Available from https://ecs.utdallas.edu/research/researchlabs/msp-lab/MSP-Podcast.html

**See `DATASET_SETUP.md` for detailed download and setup instructions.**

### Quick RAVDESS Setup:
1. Download from: https://zenodo.org/record/1188976
2. Extract `Audio_Speech_Actors_01-24.zip` to `data/ravdess/`
3. Structure should be: `data/ravdess/Actor_01/`, `data/ravdess/Actor_02/`, etc.

## Usage

### Training

Train the model on RAVDESS dataset:
```bash
python src/training/train.py --dataset ravdess --data_path data/ravdess --emotions 8 --epochs 50 --batch_size 32 --lr 0.001
```

Train on IEMOCAP:
```bash
python src/training/train.py --dataset iemocap --data_path data/iemocap --emotions 9 --epochs 50 --rnn_type BiLSTM
```

### Evaluation

Standard evaluation:
```bash
python src/evaluation/evaluate.py --model_path models/best_model.pth --dataset ravdess --data_path data/ravdess/test
```

Noise robustness evaluation:
```bash
python src/evaluation/evaluate.py --model_path models/best_model.pth --dataset ravdess --data_path data/ravdess/test --test_noise
```

### Real-Time Demo

**Interactive Mode (Recommended)**: Press '1' to start recording, '0' to stop:
```bash
python demos/realtime_demo.py --model_path models/best_model.pth --mode interactive
```

Continuous real-time mode:
```bash
python demos/realtime_demo.py --model_path models/best_model.pth --mode realtime
```

Process audio file:
```bash
python demos/realtime_demo.py --model_path models/best_model.pth --mode file --audio_file path/to/audio.wav
```

### Explainability

Generate Grad-CAM and attention visualizations:
```bash
python demos/explainability_demo.py --model_path models/best_model.pth --audio_file path/to/audio.wav --output_dir results/explainability
```

### Model Compression

Compress model for deployment:
```bash
python utils/model_compression.py --model_path models/best_model.pth --output_dir models/compressed
```

## Model Architecture

- **Input**: Mel spectrograms (128 frequency bins)
- **Preprocessing Pipeline**:
  1. RNNoise denoising for noise reduction
  2. SpecAugment for data augmentation
  3. SNR-adaptive filtering based on signal quality
- **Feature Extraction**: 
  - 4-layer CNN with BatchNorm and Dropout
  - Channels: 32 → 64 → 128 → 256
- **Temporal Modeling**: 
  - BiLSTM/GRU (2 layers, 256 hidden units)
  - Bidirectional processing for context
- **Attention Mechanism**: 
  - Multi-head attention (8 heads)
  - Weighted aggregation of temporal features
- **Classification**: 
  - Fully connected layers (512 → 256)
  - Softmax output for emotion probabilities
- **Output**: Emotion probabilities for 8-10 categories

## Key Features Implementation

### 1. Noise Robustness
- **RNNoise Integration**: Real-time noise reduction using spectral subtraction
- **SNR-Adaptive Filtering**: Adjusts denoising intensity based on estimated SNR
- **Noise Augmentation**: Training with multiple noise types (white, pink, brown, babble) at various SNR levels (-5dB to +20dB)

### 2. Extended Emotion Categories
- Support for 8-10 emotion classes (vs. typical 4-6)
- Includes: neutral, calm, happy, sad, angry, fearful, disgust, surprised, excited, frustrated
- Intensity variation support (mild vs. strong)

### 3. Temporal Modeling
- BiLSTM/GRU for capturing long-term dependencies
- Attention mechanism for focusing on important time frames
- Context-aware emotion recognition

### 4. Explainability
- **Grad-CAM**: Visualize which frequency-time regions contribute to predictions
- **Attention Heatmaps**: Show temporal attention patterns
- Helps understand model decisions and identify important acoustic cues

### 5. Real-Time Processing
- Optimized inference pipeline
- Chunk-based processing for streaming audio
- Low-latency design for live applications

### 6. Model Compression
- ONNX export for cross-platform deployment
- Dynamic quantization for reduced model size
- Optimization for edge devices

## Improving Model Accuracy

If you're experiencing low accuracy or misclassifications (e.g., angry detected as surprised), see **[IMPROVE_ACCURACY.md](IMPROVE_ACCURACY.md)** for detailed solutions.

**Quick fixes:**
1. **Retrain with class weights** (handles class imbalance):
   ```bash
   python src/training/train.py --dataset ravdess --data_path data/ravdess --emotions 8 --epochs 100
   ```

2. **Use Focal Loss** (focuses on hard examples):
   ```bash
   python src/training/train.py --dataset ravdess --data_path data/ravdess --emotions 8 --epochs 100 --use_focal_loss
   ```

3. **Train longer**: Increase epochs to 100-150 for better convergence

**Key improvements implemented:**
- ✅ Automatic class weight computation for imbalanced data
- ✅ Focal Loss option for hard-to-classify examples
- ✅ Better hyperparameters and learning rate scheduling
- ✅ Class distribution analysis

## Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Weighted F1-Score**: Class-balanced performance metric
- **Per-Class Metrics**: Precision, Recall, F1 for each emotion
- **Noise Robustness Curves**: Accuracy vs. SNR for different noise types
- **Confusion Matrix**: Detailed class-wise performance

## Dataset Information

### CREMA-D (Current Dataset)
- 91 actors (48 male, 43 female), 6 emotions
- 7,442 audio files
- 16kHz sample rate
- Emotions: angry, disgust, fearful, happy, neutral, sad

### IEMOCAP
- 10 speakers, 9 emotions
- ~12,000 utterances
- Natural conversational speech

### MSP-Podcast
- Large-scale podcast dataset
- Multiple emotion categories
- Real-world speech data

## Technical Details

- **Framework**: PyTorch 2.0+
- **Audio Processing**: LibROSA
- **Denoising**: noisereduce (RNNoise-like)
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: ONNX Runtime

## Project Structure Details

```
FDL/
├── data/                          # Dataset storage
│   ├── ravdess/                  # RAVDESS dataset
│   ├── iemocap/                  # IEMOCAP dataset
│   └── msp_podcast/              # MSP-Podcast dataset
├── models/                        # Saved models
│   ├── best_model.pth            # Best model checkpoint
│   ├── checkpoint.pth            # Latest checkpoint
│   └── compressed/               # Compressed models
├── src/
│   ├── preprocessing/
│   │   ├── audio_processing.py   # Audio loading and feature extraction
│   │   ├── denoising.py          # RNNoise and SNR-adaptive filtering
│   │   ├── augmentation.py       # SpecAugment and other augmentations
│   │   └── dataset_loader.py     # Dataset loaders
│   ├── models/
│   │   ├── ser_model.py          # Main SER model architecture
│   │   └── attention.py          # Attention mechanisms
│   ├── training/
│   │   └── train.py              # Training script
│   ├── evaluation/
│   │   ├── evaluate.py           # Evaluation script
│   │   └── metrics.py            # Metrics computation
│   ├── explainability/
│   │   ├── gradcam.py            # Grad-CAM implementation
│   │   └── attention_viz.py      # Attention visualization
│   └── inference/
│       └── realtime_inference.py # Real-time inference
├── demos/
│   ├── realtime_demo.py          # Real-time demo
│   └── explainability_demo.py    # Explainability demo
├── utils/
│   └── model_compression.py      # Model compression utilities
└── notebooks/                     # Jupyter notebooks for analysis
```

## Citation

If you use this code, please cite:

1. RAVDESS Dataset: Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English. PLOS ONE, 13(5), e0196391.

2. IEMOCAP Dataset: Busso, C., et al. (2008). IEMOCAP: Interactive emotional dyadic motion capture database. Language resources and evaluation, 42(4), 335-359.

3. MSP-Podcast Dataset: Lotfian, R., & Busso, C. (2019). Building naturalistic emotionally balanced speech corpus by retrieving emotional speech from existing podcast recordings. IEEE Transactions on Affective Computing, 10(4), 471-483.

4. RNNoise: Valin, J. M. (2018). A hybrid DSP/deep learning approach to real-time full-band speech enhancement. 2018 IEEE 20th international workshop on multimedia signal processing (MMSP).

5. SpecAugment: Park, D. S., et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. arXiv preprint arXiv:1904.08779.

