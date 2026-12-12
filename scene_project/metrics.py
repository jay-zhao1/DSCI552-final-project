"""Explicit class-column verification and macro multiclass metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(y, probabilities, mapping, probability_classes):
    ordered = [c for c, i in sorted(mapping.items(), key=lambda item: item[1])]
    if probability_classes != ordered or sorted(mapping.values()) != list(range(7)):
        raise ValueError("Softmax columns do not match the saved class mapping")
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if probabilities.shape != (len(y), 7) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite N x 7 probabilities")
    if (
        not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        or probabilities.min() < 0
    ):
        raise ValueError("Not softmax probabilities")
    predicted = probabilities.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(
        y, predicted, labels=np.arange(7), average="macro", zero_division=0
    )
    # OVR AUC requires both positive and negative examples for every class.
    auc = (
        float(
            roc_auc_score(
                y,
                probabilities,
                labels=np.arange(7),
                multi_class="ovr",
                average="macro",
            )
        )
        if len(np.unique(y)) == 7
        else None
    )
    return dict(
        n=len(y),
        accuracy=float(accuracy_score(y, predicted)),
        classification_error=float(1 - accuracy_score(y, predicted)),
        precision_macro=float(p),
        recall_macro=float(r),
        f1_macro=float(f),
        roc_auc_ovr_macro=auc,
        confusion_matrix=confusion_matrix(y, predicted, labels=np.arange(7)).tolist(),
        probability_classes=ordered,
    )
