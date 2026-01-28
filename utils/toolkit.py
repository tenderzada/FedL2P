"""
Utility functions
"""
import numpy as np
import torch


def tensor2numpy(x):
    return x.cpu().data.numpy() if x.is_cuda else x.data.numpy()


def accuracy(y_pred, y_true, nb_old, init_cls, increment):
    """
    Calculate accuracy metrics.
    """
    assert len(y_pred) == len(y_true), "Data length error."
    total_correct = np.sum(y_pred == y_true)
    total_acc = np.around(total_correct * 100 / len(y_true), decimals=2)

    # Old vs New accuracy
    old_correct = 0
    old_total = 0
    new_correct = 0
    new_total = 0

    for i, (pred, true) in enumerate(zip(y_pred, y_true)):
        if true < nb_old:
            old_total += 1
            if pred == true:
                old_correct += 1
        else:
            new_total += 1
            if pred == true:
                new_correct += 1

    old_acc = np.around(old_correct * 100 / old_total, decimals=2) if old_total > 0 else 0
    new_acc = np.around(new_correct * 100 / new_total, decimals=2) if new_total > 0 else 0

    return {
        "total": total_acc,
        "old": old_acc,
        "new": new_acc,
    }


def split_images_labels(imgs):
    images = []
    labels = []
    for item in imgs:
        images.append(item[0])
        labels.append(item[1])
    return np.array(images), np.array(labels)
