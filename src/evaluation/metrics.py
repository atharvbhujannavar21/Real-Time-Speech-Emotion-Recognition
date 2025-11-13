"""
Evaluation metrics for SER
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from typing import Dict, List, Tuple


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str] = None) -> Dict:
    """Compute classification metrics"""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Weighted averages
    precision_weighted = float(precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )[0])
    recall_weighted = float(precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )[1])
    f1_weighted = float(precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )[2])
    
    metrics = {
        'accuracy': accuracy,
        'precision_per_class': [float(p) for p in precision.tolist()],
        'recall_per_class': [float(r) for r in recall.tolist()],
        'f1_per_class': [float(f) for f in f1.tolist()],
        'support_per_class': [int(s) for s in support.tolist()],
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted
    }
    
    if labels:
        metrics['labels'] = labels
        metrics['per_class'] = {
            label: {
                'precision': float(p),
                'recall': float(r),
                'f1': float(f),
                'support': int(s)
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        }
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    save_path: str = None,
    title: str = 'Confusion Matrix'
):
    """Plot confusion matrix"""
    if len(y_true) == 0 or len(y_pred) == 0:
        print("Warning: Cannot plot confusion matrix - empty predictions/labels")
        return
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Check if confusion matrix is valid
    if cm.size == 0:
        print("Warning: Empty confusion matrix")
        return
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count'}
    )
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_noise_robustness_curves(
    results: Dict[str, Dict[float, float]],
    save_path: str = None
):
    """Plot noise robustness curves (accuracy vs SNR)"""
    plt.figure(figsize=(10, 6))
    
    for noise_type, snr_results in results.items():
        snrs = sorted(snr_results.keys())
        accuracies = [snr_results[snr] for snr in snrs]
        plt.plot(snrs, accuracies, marker='o', label=noise_type, linewidth=2)
    
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Noise Robustness Curves', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]):
    """Print detailed classification report"""
    report = classification_report(
        y_true, y_pred, target_names=labels, zero_division=0
    )
    print(report)


def plot_metrics_summary(metrics: Dict, save_path: str = None):
    """Create a comprehensive metrics visualization image"""
    if not metrics or 'labels' not in metrics:
        print("Warning: Cannot plot metrics summary - invalid metrics")
        return
    
    labels = metrics['labels']
    precision = metrics['precision_per_class']
    recall = metrics['recall_per_class']
    f1 = metrics['f1_per_class']
    support = metrics['support_per_class']
    accuracy = metrics['accuracy']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Set style
    sns.set_style("whitegrid")
    colors = sns.color_palette("husl", len(labels))
    
    # 1. Overall Accuracy (large text)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('off')
    ax1.text(0.5, 0.5, f'Overall Accuracy: {accuracy*100:.2f}%', 
             ha='center', va='center', fontsize=32, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax1.text(0.5, 0.2, f'Weighted F1-Score: {metrics["f1_weighted"]*100:.2f}%',
             ha='center', va='center', fontsize=24, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # 2. Precision per class
    ax2 = fig.add_subplot(gs[1, 0])
    bars1 = ax2.barh(labels, precision, color=colors)
    ax2.set_xlabel('Precision', fontsize=12, fontweight='bold')
    ax2.set_title('Precision per Emotion', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 1)
    ax2.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars1, precision)):
        ax2.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontweight='bold')
    
    # 3. Recall per class
    ax3 = fig.add_subplot(gs[1, 1])
    bars2 = ax3.barh(labels, recall, color=colors)
    ax3.set_xlabel('Recall', fontsize=12, fontweight='bold')
    ax3.set_title('Recall per Emotion', fontsize=14, fontweight='bold')
    ax3.set_xlim(0, 1)
    ax3.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars2, recall)):
        ax3.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontweight='bold')
    
    # 4. F1-Score per class
    ax4 = fig.add_subplot(gs[2, 0])
    bars3 = ax4.barh(labels, f1, color=colors)
    ax4.set_xlabel('F1-Score', fontsize=12, fontweight='bold')
    ax4.set_title('F1-Score per Emotion', fontsize=14, fontweight='bold')
    ax4.set_xlim(0, 1)
    ax4.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars3, f1)):
        ax4.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontweight='bold')
    
    # 5. Support (sample counts) per class
    ax5 = fig.add_subplot(gs[2, 1])
    bars4 = ax5.barh(labels, support, color=colors)
    ax5.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax5.set_title('Support (Sample Count) per Emotion', fontsize=14, fontweight='bold')
    ax5.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars4, support)):
        ax5.text(val + max(support)*0.02, i, f'{int(val)}', va='center', fontweight='bold')
    
    # Overall title
    fig.suptitle('Model Evaluation Metrics Summary', fontsize=18, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

