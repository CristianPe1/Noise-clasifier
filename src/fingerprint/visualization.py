"""Visualization functions for noise fingerprint analysis."""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: Optional[str] = None
) -> None:
    """
    Plot confusion matrix.

    Args:
        cm: Confusion matrix
        class_names: Class names
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(8, 6))

    if HAS_SEABORN:
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
    else:
        # Fallback to matplotlib imshow
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)

        # Add text annotations
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Noise Fingerprint Confusion Matrix')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
