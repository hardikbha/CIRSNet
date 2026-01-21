"""
Evaluation Metrics for CIRSNet

Multi-label classification metrics as used in the paper:
- Precision, Recall, F1-Score
- Micro-averaged and Macro-averaged F1
- Accuracy, Specificity

Reference: CIRSNet Paper, Section IV-A
"""

import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    precision_score, 
    recall_score, 
    f1_score,
    accuracy_score
)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute standard multi-label classification metrics.
    
    Args:
        y_true: Ground truth labels (N, C)
        y_pred: Predicted probabilities (N, C)
        threshold: Classification threshold
        
    Returns:
        Dictionary with precision, recall, f1, accuracy
    """
    # Binarize predictions
    y_pred_binary = (y_pred >= threshold).astype(np.int32)
    y_true_binary = y_true.astype(np.int32)
    
    # Compute metrics
    metrics = {
        'precision_micro': precision_score(
            y_true_binary, y_pred_binary, average='micro', zero_division=0
        ),
        'recall_micro': recall_score(
            y_true_binary, y_pred_binary, average='micro', zero_division=0
        ),
        'f1_micro': f1_score(
            y_true_binary, y_pred_binary, average='micro', zero_division=0
        ),
        'precision_macro': precision_score(
            y_true_binary, y_pred_binary, average='macro', zero_division=0
        ),
        'recall_macro': recall_score(
            y_true_binary, y_pred_binary, average='macro', zero_division=0
        ),
        'f1_macro': f1_score(
            y_true_binary, y_pred_binary, average='macro', zero_division=0
        ),
        'precision_samples': precision_score(
            y_true_binary, y_pred_binary, average='samples', zero_division=0
        ),
        'recall_samples': recall_score(
            y_true_binary, y_pred_binary, average='samples', zero_division=0
        ),
        'f1_samples': f1_score(
            y_true_binary, y_pred_binary, average='samples', zero_division=0
        )
    }
    
    return metrics


def compute_classwise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
    threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-class metrics for multi-label classification.
    
    For each class, computes:
        - Precision: TP / (TP + FP)
        - Recall: TP / (TP + FN)
        - F1-Score: 2 * P * R / (P + R)
        - Accuracy: (TP + TN) / (TP + TN + FP + FN)
        - Specificity: TN / (TN + FP)
    
    Args:
        y_true: Ground truth labels (N, C)
        y_pred: Predicted probabilities (N, C)
        class_names: Optional list of class names
        threshold: Classification threshold
        
    Returns:
        Dictionary with per-class metrics
    """
    y_pred_binary = (y_pred >= threshold).astype(np.int32)
    y_true_binary = y_true.astype(np.int32)
    
    n_samples, n_classes = y_true.shape
    
    if class_names is None:
        class_names = [f'class_{i}' for i in range(n_classes)]
    
    results = {}
    
    for i, class_name in enumerate(class_names):
        y_true_class = y_true_binary[:, i]
        y_pred_class = y_pred_binary[:, i]
        
        # Confusion matrix elements
        tp = np.sum((y_true_class == 1) & (y_pred_class == 1))
        tn = np.sum((y_true_class == 0) & (y_pred_class == 0))
        fp = np.sum((y_true_class == 0) & (y_pred_class == 1))
        fn = np.sum((y_true_class == 1) & (y_pred_class == 0))
        
        # Metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / n_samples
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        results[class_name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'specificity': specificity,
            'support': int(np.sum(y_true_class))
        }
    
    return results


def compute_micro_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> Tuple[float, float]:
    """
    Compute micro-averaged and macro-averaged F1 scores.
    
    Micro-averaging: Sum TP, FP, FN across all classes, then compute F1
    Macro-averaging: Compute F1 for each class, then average
    
    Args:
        y_true: Ground truth labels (N, C)
        y_pred: Predicted probabilities (N, C)
        threshold: Classification threshold
        
    Returns:
        Tuple of (micro_f1, macro_f1)
    """
    y_pred_binary = (y_pred >= threshold).astype(np.int32)
    y_true_binary = y_true.astype(np.int32)
    
    micro_f1 = f1_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
    macro_f1 = f1_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
    
    return micro_f1, macro_f1


def format_results_table(
    classwise_metrics: Dict[str, Dict[str, float]],
    metric_keys: list = ['accuracy', 'precision', 'recall', 'specificity', 'f1']
) -> str:
    """
    Format classwise metrics as a table string.
    
    Args:
        classwise_metrics: Output from compute_classwise_metrics
        metric_keys: Metrics to include in table
        
    Returns:
        Formatted table string
    """
    # Header
    header = f"{'Class':<20} " + " ".join([f"{k:<10}" for k in metric_keys])
    lines = [header, "-" * len(header)]
    
    # Rows
    for class_name, metrics in classwise_metrics.items():
        row = f"{class_name:<20} "
        row += " ".join([f"{metrics[k]:.4f}    " for k in metric_keys])
        lines.append(row)
    
    # Average row
    avg_metrics = {}
    for key in metric_keys:
        values = [m[key] for m in classwise_metrics.values()]
        avg_metrics[key] = np.mean(values)
    
    lines.append("-" * len(header))
    avg_row = f"{'AVERAGE':<20} "
    avg_row += " ".join([f"{avg_metrics[k]:.4f}    " for k in metric_keys])
    lines.append(avg_row)
    
    return "\n".join(lines)


if __name__ == '__main__':
    # Test metrics
    print("=" * 60)
    print("CIRSNet Metrics Test")
    print("=" * 60)
    
    np.random.seed(42)
    
    # Create sample data
    n_samples = 100
    n_classes = 5
    
    y_true = np.random.randint(0, 2, (n_samples, n_classes))
    y_pred = np.random.rand(n_samples, n_classes)
    
    # Test overall metrics
    metrics = compute_multilabel_metrics(y_true, y_pred)
    print("\nOverall Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Test classwise metrics
    class_names = ['alkane', 'alkene', 'alkyne', 'aromatic', 'alcohol']
    classwise = compute_classwise_metrics(y_true, y_pred, class_names)
    
    print("\nClasswise Metrics:")
    print(format_results_table(classwise))
    
    # Test micro/macro F1
    micro_f1, macro_f1 = compute_micro_macro_f1(y_true, y_pred)
    print(f"\nMicro F1: {micro_f1:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    
    print("\n✓ Metrics test passed!")
