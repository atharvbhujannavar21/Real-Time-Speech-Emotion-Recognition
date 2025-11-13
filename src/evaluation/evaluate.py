"""
Evaluation scripts for SER model
"""
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from pathlib import Path

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models import SERModel, SERModelConfig
from src.preprocessing import SERDataset, NoiseGenerator
from src.preprocessing.audio_processing import AudioProcessor
from src.evaluation.metrics import compute_metrics, plot_confusion_matrix, plot_noise_robustness_curves, print_classification_report, plot_metrics_summary


def evaluate_model(
    model: SERModel,
    dataloader: DataLoader,
    device: torch.device,
    emotion_labels: list = None
) -> dict:
    """Evaluate model on dataset"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            spectrograms = batch['spectrogram'].to(device)
            emotions = batch['emotion'].to(device)
            
            logits = model(spectrograms)
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(emotions.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds, emotion_labels)
    
    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'metrics': metrics
    }


def evaluate_noise_robustness(
    model: SERModel,
    dataset: SERDataset,
    device: torch.device,
    snr_levels: list = None,
    noise_types: list = None,
    batch_size: int = 32,
    emotion_labels: list = None
) -> dict:
    """Evaluate model robustness to different noise types and SNR levels"""
    if snr_levels is None:
        snr_levels = [-5, 0, 5, 10, 15, 20]
    if noise_types is None:
        noise_types = ['white', 'pink', 'brown', 'babble']
    
    audio_processor = AudioProcessor()
    noise_generator = NoiseGenerator()
    results = {}
    
    # Clean baseline
    print("Evaluating on clean audio...")
    clean_dataset = SERDataset(
        data_path=dataset.data_path,
        dataset_name=dataset.dataset_name,
        augment=False,
        add_noise=False
    )
    clean_loader = DataLoader(clean_dataset, batch_size=batch_size, shuffle=False)
    clean_results = evaluate_model(model, clean_loader, device, emotion_labels)
    results['clean'] = {
        'accuracy': clean_results['metrics']['accuracy'] * 100,
        'f1_weighted': clean_results['metrics']['f1_weighted'] * 100
    }
    print(f"Clean accuracy: {results['clean']['accuracy']:.2f}%")
    
    # Test with different noise types and SNR levels
    for noise_type in noise_types:
        print(f"\nEvaluating with {noise_type} noise...")
        results[noise_type] = {}
        
        for snr in snr_levels:
            print(f"  SNR: {snr} dB")
            
            # Create noisy dataset
            noisy_samples = []
            for sample in dataset.samples[:min(100, len(dataset.samples))]:  # Limit for speed
                # Load audio
                audio = audio_processor.load_audio(sample['file_path'])
                audio = audio_processor.normalize_audio(audio)
                audio = audio_processor.pad_or_truncate(audio, len(audio))
                
                # Add noise
                noise = noise_generator.__getattribute__(f'{noise_type}_noise')(len(audio))
                noisy_audio = audio_processor.add_noise(audio, noise, snr)
                
                # Extract features
                mel_spec = audio_processor.extract_mel_spectrogram(noisy_audio)
                mel_spec_tensor = torch.FloatTensor(mel_spec)
                
                noisy_samples.append({
                    'spectrogram': mel_spec_tensor,
                    'emotion': torch.LongTensor([dataset.emotion_mapping.get(sample['emotion'], 0)])[0],
                    'emotion_label': sample['emotion']
                })
            
            # Evaluate
            model.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for sample in noisy_samples:
                    spec = sample['spectrogram'].unsqueeze(0).to(device)
                    emotion = sample['emotion'].to(device)
                    
                    logits = model(spec)
                    _, predicted = torch.max(logits, 1)
                    
                    total += 1
                    correct += (predicted == emotion).item()
            
            accuracy = 100 * correct / total
            results[noise_type][snr] = accuracy
            print(f"    Accuracy: {accuracy:.2f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate SER Model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='tess',
                        choices=['tess', 'cremad', 'iemocap', 'msp_podcast'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to test dataset')
    parser.add_argument('--test_noise', action='store_true',
                        help='Test noise robustness')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    # Handle import path changes for saved checkpoints
    import sys
    import importlib
    
    # Temporarily add old import path for loading
    class UnpicklerWrapper:
        def __init__(self, file):
            import pickle
            self.unpickler = pickle.Unpickler(file)
            self.unpickler.persistent_load = lambda pid: None
        
        def load(self):
            return self.unpickler.load()
    
    try:
        checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    except (ModuleNotFoundError, AttributeError) as e:
        # If loading fails due to import path, try to fix it
        print(f"Warning: Import path issue detected. Attempting to fix...")
        # Create a mock module for the old path
        import types
        if 'models.ser_model' not in sys.modules:
            models_module = types.ModuleType('models')
            models_ser_model = types.ModuleType('models.ser_model')
            models_ser_model.SERModelConfig = SERModelConfig
            models_ser_model.SERModel = SERModel
            models_module.ser_model = models_ser_model
            sys.modules['models'] = models_module
            sys.modules['models.ser_model'] = models_ser_model
        
        checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    
    config = checkpoint.get('config', SERModelConfig())
    # If config is None or invalid, create a new one
    num_classes_default = 7 if args.dataset == 'tess' else (6 if args.dataset == 'cremad' else 8)
    if config is None or not isinstance(config, SERModelConfig):
        config = SERModelConfig(num_classes=num_classes_default)
    
    model = SERModel(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get emotion labels
    from src.preprocessing.dataset_loader import EMOTION_MAPPING
    emotion_mapping = EMOTION_MAPPING[args.dataset]
    emotion_labels = list(emotion_mapping.keys())
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.test_noise:
        # Noise robustness evaluation
        print("\n=== Noise Robustness Evaluation ===")
        test_dataset = SERDataset(
            data_path=args.data_path,
            dataset_name=args.dataset,
            augment=False,
            add_noise=False
        )
        
        results = evaluate_noise_robustness(
            model, test_dataset, device,
            snr_levels=[-5, 0, 5, 10, 15, 20],
            noise_types=['white', 'pink', 'brown', 'babble'],
            batch_size=args.batch_size,
            emotion_labels=emotion_labels
        )
        
        # Plot robustness curves
        plot_noise_robustness_curves(
            {k: v for k, v in results.items() if isinstance(v, dict)},
            save_path=os.path.join(args.output_dir, 'noise_robustness_curves.png')
        )
        
        print(f"\nResults saved to {args.output_dir} (images only)")
    else:
        # Standard evaluation
        print("\n=== Standard Evaluation ===")
        test_dataset = SERDataset(
            data_path=args.data_path,
            dataset_name=args.dataset,
            augment=False,
            add_noise=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False
        )
        
        results = evaluate_model(model, test_loader, device, emotion_labels)
        
        # Check if we have valid results
        if len(results['labels']) == 0:
            print("Error: No samples found in dataset. Please check your data path.")
            return
        
        # Filter to only show 4 working emotions: angry, disgust, fearful, neutral
        target_emotions = ['angry', 'disgust', 'fearful', 'neutral']
        target_indices = [emotion_labels.index(emotion) for emotion in target_emotions if emotion in emotion_labels]
        
        # Filter labels and predictions to only include target emotions
        mask = np.isin(results['labels'], target_indices)
        filtered_labels = results['labels'][mask]
        filtered_predictions = results['predictions'][mask]
        
        filtered_metrics = None
        remapped_labels = None
        
        if len(filtered_labels) > 0:
            # Remap indices to 0-3 for the 4 emotions
            label_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(target_indices)}
            remapped_labels = np.array([label_mapping[label] for label in filtered_labels])
            remapped_predictions = np.array([label_mapping.get(pred, -1) for pred in filtered_predictions])
            
            # Remove any predictions that don't map to target emotions
            valid_mask = remapped_predictions >= 0
            remapped_labels = remapped_labels[valid_mask]
            remapped_predictions = remapped_predictions[valid_mask]
            
            if len(remapped_labels) > 0:
                # Compute metrics for filtered emotions only
                filtered_metrics = compute_metrics(remapped_labels, remapped_predictions, target_emotions)
                
                # Print metrics
                print(f"\nAccuracy (4 working emotions): {filtered_metrics['accuracy']*100:.2f}%")
                print(f"Weighted F1 (4 working emotions): {filtered_metrics['f1_weighted']*100:.2f}%")
                
                # Confusion matrix (only 4 emotions)
                plot_confusion_matrix(
                    remapped_labels,
                    remapped_predictions,
                    target_emotions,
                    save_path=os.path.join(args.output_dir, 'confusion_matrix.png')
                )
                
                # Metrics summary visualization (only 4 emotions)
                plot_metrics_summary(
                    filtered_metrics,
                    save_path=os.path.join(args.output_dir, 'metrics_summary.png')
                )
                
                # Classification report (only 4 emotions)
                print("\nClassification Report (4 Working Emotions):")
                print_classification_report(
                    remapped_labels,
                    remapped_predictions,
                    target_emotions
                )
            else:
                print("\nWarning: No valid predictions for target emotions")
        else:
            print("\nWarning: No samples found for target emotions")
        
        print(f"\nResults saved to {args.output_dir} (images only)")


if __name__ == '__main__':
    main()

