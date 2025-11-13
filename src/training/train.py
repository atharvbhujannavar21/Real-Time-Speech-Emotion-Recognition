"""
Training script for SER model
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
from pathlib import Path

import sys
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models import SERModel, SERModelConfig
from src.preprocessing import SERDataset
from src.training.utils import compute_class_weights, print_class_distribution


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch in pbar:
        spectrograms = batch['spectrogram'].to(device)
        emotions = batch['emotion'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(spectrograms)
        loss = criterion(logits, emotions)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(logits.data, 1)
        total += emotions.size(0)
        correct += (predicted == emotions).sum().item()
        
        pbar.set_postfix({
            'loss': running_loss / len(dataloader),
            'acc': 100 * correct / total
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            spectrograms = batch['spectrogram'].to(device)
            emotions = batch['emotion'].to(device)
            
            logits = model(spectrograms)
            loss = criterion(logits, emotions)
            
            running_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += emotions.size(0)
            correct += (predicted == emotions).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(emotions.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc, all_preds, all_labels


def train_model(
    train_dataset,
    val_dataset,
    config: SERModelConfig,
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device: str = None,
    save_dir: str = 'models',
    resume_from: str = None,
    use_class_weights: bool = True,
    emotion_labels: list = None
):
    """Train SER model
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        config: Model configuration
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        device: Device to train on
        save_dir: Directory to save models
        resume_from: Path to checkpoint to resume from
        use_class_weights: Whether to use class weights for imbalanced data
        emotion_labels: List of emotion label names for printing
    """
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    
    # Print class distribution
    print("\n=== Training Set Distribution ===")
    print_class_distribution(train_dataset, emotion_labels)
    
    # Compute class weights if requested
    class_weights = None
    if use_class_weights:
        print("\nComputing class weights...")
        class_weights = compute_class_weights(train_dataset, config.num_classes)
        class_weights = class_weights.to(device)
        print("Class weights:", class_weights.cpu().numpy())
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    model = SERModel(config).to(device)
    
    # Loss function - use CrossEntropy with class weights
    print("\nUsing CrossEntropy Loss")
    if use_class_weights:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Class weights applied to loss function")
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer with better hyperparameters
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    # ReduceLROnPlateau: verbose parameter available in PyTorch 1.12+
    try:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
    except TypeError:
        # Fallback for older PyTorch versions
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_val_acc = 0.0
    
    if resume_from and os.path.exists(resume_from):
        try:
            print(f"Resuming from {resume_from}")
            checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            print("Starting training from scratch.")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(save_dir, 'logs'))
    
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch+1
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_labels = validate(
            model, val_loader, criterion, device
        )
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(save_dir, 'best_model.pth')
            try:
                # Save to temporary file first, then rename (atomic operation)
                temp_path = best_model_path + '.tmp'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'best_val_acc': best_val_acc,
                    'config': config
                }, temp_path)
                # Atomic rename
                if os.path.exists(best_model_path):
                    os.replace(temp_path, best_model_path)
                else:
                    os.rename(temp_path, best_model_path)
                print(f"Saved best model with val acc: {val_acc:.2f}%")
            except Exception as e:
                print(f"Warning: Could not save best model: {e}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(save_dir, 'checkpoint.pth')
        try:
            # Save to temporary file first, then rename (atomic operation)
            temp_path = checkpoint_path + '.tmp'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'config': config
            }, temp_path)
            # Atomic rename
            if os.path.exists(checkpoint_path):
                os.replace(temp_path, checkpoint_path)
            else:
                os.rename(temp_path, checkpoint_path)
        except Exception as e:
            print(f"Warning: Could not save checkpoint: {e}")
            print("Training will continue, but checkpoint was not saved.")
    
    writer.close()
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train SER Model')
    parser.add_argument('--dataset', type=str, default='cremad',
                        choices=['tess', 'cremad', 'iemocap', 'msp_podcast'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to dataset (default: data/cremad or data/tess)')
    parser.add_argument('--emotions', type=int, default=6,
                        help='Number of emotion classes (7 for TESS, 6 for CREMA-D)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--rnn_type', type=str, default='BiLSTM',
                        choices=['LSTM', 'GRU', 'BiLSTM', 'BiGRU'],
                        help='RNN type')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--use_class_weights', action='store_true', default=True,
                        help='Use class weights to handle imbalance (default: True)')
    parser.add_argument('--no_class_weights', dest='use_class_weights', action='store_false',
                        help='Disable class weights')
    args = parser.parse_args()
    
    # Set default data path if not provided
    if args.data_path is None:
        if args.dataset == 'cremad':
            args.data_path = 'data/cremad'
        elif args.dataset == 'tess':
            args.data_path = 'data/tess'
        else:
            raise ValueError(f"Please provide --data_path for dataset {args.dataset}")
    
    # Emotion labels based on dataset
    if args.dataset == 'tess':
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    elif args.dataset == 'cremad':
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust']
    elif args.dataset == 'iemocap':
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'excited', 'fearful', 'disgust', 'surprised', 'frustrated']
    else:
        emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    # Create model config
    config = SERModelConfig(
        num_classes=args.emotions,
        rnn_type=args.rnn_type,
        use_attention=True
    )
    
    # Load datasets
    print("Loading datasets...")
    full_dataset = SERDataset(
        data_path=args.data_path,
        dataset_name=args.dataset,
        augment=True,
        add_noise=True
    )
    
    # Split into train and validation
    dataset_size = len(full_dataset)
    val_size = int(args.val_split * dataset_size)
    train_size = dataset_size - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Update train dataset to enable augmentation
    train_dataset.dataset.augment = True
    train_dataset.dataset.add_noise = True
    val_dataset.dataset.augment = False
    val_dataset.dataset.add_noise = False
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Train
    train_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        save_dir=args.save_dir,
        resume_from=args.resume,
        use_class_weights=args.use_class_weights,
        emotion_labels=emotion_labels
    )


if __name__ == '__main__':
    main()

