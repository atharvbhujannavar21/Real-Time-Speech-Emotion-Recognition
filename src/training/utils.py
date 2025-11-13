"""
Utility functions for training
"""
import torch
import numpy as np
from collections import Counter
from torch.utils.data import Dataset


def compute_class_weights(dataset: Dataset, num_classes: int) -> torch.Tensor:
    """
    Compute class weights to handle class imbalance
    
    Uses inverse frequency weighting: weight = total_samples / (num_classes * class_samples)
    
    Args:
        dataset: Dataset to compute weights from (can be Subset from random_split)
        num_classes: Number of classes
        
    Returns:
        Tensor of shape (num_classes,) with weights for each class
    """
    # Handle Subset from random_split
    actual_dataset = dataset
    if hasattr(dataset, 'dataset'):
        actual_dataset = dataset.dataset
    
    # Count samples per class
    class_counts = Counter()
    
    for i in range(len(dataset)):
        sample = dataset[i]
        if isinstance(sample, dict):
            emotion = sample.get('emotion', sample.get('emotion_id', 0))
        else:
            emotion = sample[1]  # Assume (data, label) tuple
        
        if isinstance(emotion, torch.Tensor):
            emotion = emotion.item()
        
        class_counts[emotion] += 1
    
    # Compute weights: inverse frequency
    total_samples = sum(class_counts.values())
    weights = torch.zeros(num_classes, dtype=torch.float32)
    
    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 1)  # Avoid division by zero
        # Inverse frequency weighting
        weights[class_idx] = total_samples / (num_classes * count)
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    
    return weights


def print_class_distribution(dataset: Dataset, emotion_labels: list = None):
    """
    Print class distribution in dataset
    
    Args:
        dataset: Dataset to analyze (can be Subset from random_split)
        emotion_labels: Optional list of emotion label names
    """
    # Handle Subset from random_split
    actual_dataset = dataset
    if hasattr(dataset, 'dataset'):
        actual_dataset = dataset.dataset
    
    class_counts = Counter()
    
    for i in range(len(dataset)):
        sample = dataset[i]
        if isinstance(sample, dict):
            emotion = sample.get('emotion', sample.get('emotion_id', 0))
        else:
            emotion = sample[1]
        
        if isinstance(emotion, torch.Tensor):
            emotion = emotion.item()
        
        class_counts[emotion] += 1
    
    print("\n=== Class Distribution ===")
    total = sum(class_counts.values())
    
    for class_idx in sorted(class_counts.keys()):
        count = class_counts[class_idx]
        percentage = 100 * count / total
        label = emotion_labels[class_idx] if emotion_labels and class_idx < len(emotion_labels) else f"Class {class_idx}"
        print(f"{label:15s}: {count:4d} samples ({percentage:5.2f}%)")
    
    print(f"{'Total':15s}: {total:4d} samples")
    print("=" * 40)

