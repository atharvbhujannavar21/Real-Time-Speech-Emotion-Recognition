"""
Speech Emotion Recognition Demo for Presentation
This script demonstrates the SER model working on audio files
"""
import argparse
import torch
import numpy as np
import sys
import os
import io
from pathlib import Path

# Fix Unicode encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.inference.realtime_inference import RealtimeSER


def print_header():
    """Print a nice header"""
    print("\n" + "="*70)
    print(" " * 15 + "SPEECH EMOTION RECOGNITION DEMO")
    print("="*70 + "\n")


def print_results(predictions, emotion_labels):
    """Print prediction results in a nice format"""
    # Sort predictions by probability
    sorted_preds = sorted(
        zip(emotion_labels, predictions),
        key=lambda x: x[1],
        reverse=True
    )
    
    print("\n" + "-"*70)
    print(" " * 25 + "PREDICTION RESULTS")
    print("-"*70)
    
    # Top prediction
    top_emotion, top_prob = sorted_preds[0]
    print(f"\n>>> PREDICTED EMOTION: {top_emotion.upper()}")
    print(f"    Confidence: {top_prob*100:.2f}%")
    
    # Confidence bar
    bar_length = 50
    filled = int(bar_length * top_prob)
    bar = "#" * filled + "-" * (bar_length - filled)
    print(f"    [{bar}]")
    
    # Top 3 predictions
    print(f"\n>>> TOP 3 PREDICTIONS:")
    print("-"*70)
    for i, (emotion, prob) in enumerate(sorted_preds[:3], 1):
        bar_length = 40
        filled = int(bar_length * prob)
        bar = "#" * filled + "-" * (bar_length - filled)
        print(f"    {i}. {emotion.upper():12s} {prob*100:6.2f}% [{bar}]")
    
    # All predictions
    print(f"\n>>> ALL EMOTIONS:")
    print("-"*70)
    for emotion, prob in sorted_preds:
        bar_length = 30
        filled = int(bar_length * prob)
        bar = "#" * filled + "-" * (bar_length - filled)
        print(f"    {emotion:12s} {prob*100:6.2f}% [{bar}]")
    
    print("-"*70 + "\n")


def demo_single_file(audio_path, model_path, emotion_labels, use_denoising=True, verbose_denoising=False):
    """Demo on a single audio file"""
    print(f"\n>>> Processing audio file: {audio_path}")
    if use_denoising:
        print("    Denoising: ENABLED")
    else:
        print("    Denoising: DISABLED")
    print("    Please wait...\n")
    
    try:
        # Initialize SER
        ser = RealtimeSER(
            model_path=model_path,
            emotion_labels=emotion_labels,
            use_denoising=use_denoising,
            verbose_denoising=verbose_denoising
        )
        
        # Predict
        predictions = ser.predict_from_file(audio_path)
        
        # Show denoising info if available
        if use_denoising and hasattr(ser, 'last_denoising_info') and ser.last_denoising_info:
            info = ser.last_denoising_info
            if info.get('snr_estimated') is not None:
                print(f"\n  [Denoising Info] Estimated SNR: {info['snr_estimated']:.1f} dB")
            if info.get('denoising_applied'):
                print(f"  [Denoising Info] Denoising applied: {info.get('method', 'unknown')}")
        
        # Convert to list in correct order
        pred_list = [predictions[label] for label in emotion_labels]
        
        # Print results
        print_results(pred_list, emotion_labels)
        
        return predictions
        
    except Exception as e:
        print(f"ERROR: Error processing file: {e}")
        import traceback
        traceback.print_exc()
        return None


def demo_multiple_files(audio_dir, model_path, emotion_labels, num_files=5, use_denoising=True, verbose_denoising=False):
    """Demo on multiple files from a directory"""
    print(f"\n>>> Processing {num_files} files from: {audio_dir}")
    if use_denoising:
        print("    Denoising: ENABLED")
    else:
        print("    Denoising: DISABLED")
    print()
    
    # Find audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.m4a']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(Path(audio_dir).rglob(f'*{ext}'))
    
    if len(audio_files) == 0:
        print(f"ERROR: No audio files found in {audio_dir}")
        return
    
    # Limit number of files
    audio_files = audio_files[:num_files]
    
    # Initialize SER once
    print("Loading model...")
    ser = RealtimeSER(
        model_path=model_path,
        emotion_labels=emotion_labels,
        use_denoising=use_denoising,
        verbose_denoising=verbose_denoising
    )
    print("Model loaded!\n")
    
    results = []
    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n{'='*70}")
        print(f"File {i}/{len(audio_files)}: {audio_file.name}")
        print(f"{'='*70}")
        
        try:
            predictions = ser.predict_from_file(str(audio_file))
            pred_list = [predictions[label] for label in emotion_labels]
            print_results(pred_list, emotion_labels)
            
            top_emotion, top_prob = max(predictions.items(), key=lambda x: x[1])
            results.append({
                'file': audio_file.name,
                'emotion': top_emotion,
                'confidence': top_prob
            })
            
        except Exception as e:
            print(f"ERROR: Error processing {audio_file.name}: {e}")
            continue
    
    # Summary
    print("\n" + "="*70)
    print(" " * 25 + "SUMMARY")
    print("="*70)
    for result in results:
        print(f"   {result['file']:40s} → {result['emotion'].upper():12s} ({result['confidence']*100:.1f}%)")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Speech Emotion Recognition Demo for Presentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Demo on a single file
  python demo.py --audio_file data/cremad/Actor_01/Angry_01.wav
  
  # Demo on multiple files from directory
  python demo.py --audio_dir data/cremad --num_files 5
  
  # Use custom model
  python demo.py --audio_file test.wav --model_path models/custom_model.pth
        """
    )
    
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                        help='Path to trained model (default: models/best_model.pth)')
    parser.add_argument('--audio_file', type=str, default=None,
                        help='Path to single audio file to process')
    parser.add_argument('--audio_dir', type=str, default=None,
                        help='Directory containing audio files to process')
    parser.add_argument('--num_files', type=int, default=5,
                        help='Number of files to process from directory (default: 5)')
    parser.add_argument('--dataset', type=str, default='cremad',
                        choices=['cremad', 'tess', 'ravdess'],
                        help='Dataset type for emotion labels (default: cremad)')
    parser.add_argument('--denoise', action='store_true', default=True,
                        help='Enable denoising (default: True)')
    parser.add_argument('--no-denoise', dest='denoise', action='store_false',
                        help='Disable denoising')
    parser.add_argument('--verbose-denoising', action='store_true', default=False,
                        help='Show detailed denoising information')
    
    args = parser.parse_args()
    
    # Set emotion labels based on dataset
    if args.dataset == 'cremad':
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust']
    elif args.dataset == 'tess':
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    else:  # ravdess
        emotion_labels = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    # Print header
    print_header()
    
    # Check model exists
    if not os.path.exists(args.model_path):
        print(f"ERROR: Model file not found: {args.model_path}")
        print("       Please train a model first or specify the correct path.")
        return
    
    # Run demo
    if args.audio_file:
        # Single file demo
        if not os.path.exists(args.audio_file):
            print(f"ERROR: Audio file not found: {args.audio_file}")
            return
        
        demo_single_file(args.audio_file, args.model_path, emotion_labels, 
                        use_denoising=args.denoise, verbose_denoising=args.verbose_denoising)
        
    elif args.audio_dir:
        # Multiple files demo
        if not os.path.exists(args.audio_dir):
            print(f"ERROR: Directory not found: {args.audio_dir}")
            return
        
        demo_multiple_files(args.audio_dir, args.model_path, emotion_labels, args.num_files,
                           use_denoising=args.denoise, verbose_denoising=args.verbose_denoising)
        
    else:
        # No input specified - show help
        parser.print_help()
        print("\n" + "="*70)
        print("TIP: Use --audio_file for single file or --audio_dir for multiple files")
        print("="*70 + "\n")


if __name__ == '__main__':
    main()

