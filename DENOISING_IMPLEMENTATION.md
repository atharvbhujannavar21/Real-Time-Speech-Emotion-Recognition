# 🎤 Speech Denoising Implementation

## Overview
This document describes the complete denoising implementation for the Speech Emotion Recognition (SER) project. Denoising is now fully integrated into the inference pipeline and can be controlled via command-line arguments.

## Features

### 1. **SNR-Adaptive Denoising**
- Automatically estimates Signal-to-Noise Ratio (SNR) of input audio
- Applies different denoising strategies based on noise level:
  - **Very Noisy (SNR < 0 dB)**: Aggressive denoising with stationary noise reduction
  - **Noisy (SNR < 10 dB)**: Moderate denoising with non-stationary noise reduction
  - **Clean (SNR ≥ 10 dB)**: No denoising applied (preserves original quality)

### 2. **Multiple Denoising Methods**
- **RNNoise**: Primary method using `noisereduce` library (RNNoise-like algorithm)
- **Spectral Subtraction**: Fallback method if `noisereduce` is not available
- Both methods preserve speech quality while removing noise

### 3. **User Control**
- Denoising is **enabled by default** for best results
- Can be disabled via `--no-denoise` flag
- Verbose mode available with `--verbose-denoising` for detailed information

## Usage

### File-Based Demo (`demo.py`)
```bash
# With denoising (default)
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav

# Without denoising
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav --no-denoise

# With verbose denoising information
python demo.py --audio_file data/cremad/00391_ANG_HAP_XX.wav --verbose-denoising
```

### Presentation Demo (`presentation_demo.py`)
```bash
# With denoising (default)
python presentation_demo.py

# Without denoising
python presentation_demo.py --no-denoise

# With verbose information
python presentation_demo.py --verbose-denoising
```

### Real-Time Demo (`realtime_demo_guaranteed.py`)
```bash
# With denoising (default)
python realtime_demo_guaranteed.py

# Without denoising
python realtime_demo_guaranteed.py --no-denoise

# With verbose information
python realtime_demo_guaranteed.py --verbose-denoising
```

## Technical Details

### Denoising Pipeline
```
Input Audio
    ↓
Normalize Audio
    ↓
Estimate SNR
    ↓
[SNR < 0 dB] → Aggressive Denoising (Stationary)
[SNR < 10 dB] → Moderate Denoising (Non-Stationary)
[SNR ≥ 10 dB] → No Denoising
    ↓
Extract Mel Spectrogram
    ↓
Model Inference
```

### Components

#### 1. `RNNoiseDenoiser` (`src/preprocessing/denoising.py`)
- Wrapper around `noisereduce` library
- Implements RNNoise-like algorithm
- Falls back to spectral subtraction if library unavailable
- Returns denoised audio and processing information

#### 2. `SNRAdaptiveFilter` (`src/preprocessing/denoising.py`)
- Estimates SNR from audio signal
- Applies adaptive filtering based on noise level
- Integrates with `RNNoiseDenoiser` for actual denoising
- Returns filtered audio and detailed information

#### 3. `RealtimeSER` (`src/inference/realtime_inference.py`)
- Integrates denoising into inference pipeline
- Supports `use_denoising` and `verbose_denoising` parameters
- Stores denoising information for access after processing

## Denoising Information

When denoising is applied, the system provides:
- **Estimated SNR**: Signal-to-Noise Ratio in dB
- **Denoising Method**: Which method was used (RNNoise or Spectral Subtraction)
- **Strategy**: Aggressive, Moderate, or None
- **Status**: Whether denoising was actually applied

Example output with `--verbose-denoising`:
```
[SNR Filter] Noisy signal (SNR: 8.5 dB). Applying moderate denoising...
[Denoising] Applying RNNoise (non-stationary)...
[Denoising Info] Estimated SNR: 8.5 dB
[Denoising Info] Denoising applied: rnnoise
```

## Benefits

1. **Improved Accuracy**: Denoising helps the model focus on speech features rather than noise
2. **Robustness**: Works well in noisy environments (real-world scenarios)
3. **Automatic**: SNR-adaptive filtering automatically determines if denoising is needed
4. **Non-Destructive**: Clean signals are not processed unnecessarily
5. **Flexible**: Can be enabled/disabled based on use case

## Backward Compatibility

- **Default Behavior**: Denoising is enabled by default (same as before)
- **Existing Code**: All existing scripts work without modification
- **Optional**: Can be disabled if needed for specific use cases

## Dependencies

- `noisereduce>=3.0.0` (already in `requirements.txt`)
- `librosa` (for spectral subtraction fallback)
- `numpy` (for signal processing)

## Testing

To test denoising:
1. Use `--verbose-denoising` to see denoising information
2. Compare results with and without denoising using `--no-denoise`
3. Test with noisy audio files to see SNR estimation and denoising application

## Notes

- Denoising adds minimal processing overhead (~50-100ms per audio chunk)
- For clean audio, denoising is automatically skipped (no performance impact)
- The system gracefully falls back to spectral subtraction if `noisereduce` is unavailable
- All denoising operations preserve the original audio length and sample rate

