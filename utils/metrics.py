import numpy as np


def accuracy(y_true, y_pred):
    """
    Classification accuracy.

    y_true: (n_samples,)
    y_pred: (n_samples,)
    """

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred):
    """
    Compute confusion matrix.

    Rows    = actual classes
    Columns = predicted classes
    """

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    classes = np.unique(
        np.concatenate([y_true, y_pred])
    )

    class_to_index = {
        cls: i for i, cls in enumerate(classes)
    }

    matrix = np.zeros(
        (len(classes), len(classes)),
        dtype=int
    )

    for true, pred in zip(y_true, y_pred):
        matrix[
            class_to_index[true],
            class_to_index[pred]
        ] += 1

    return matrix


def precision(y_true, y_pred, average='binary'):
    """
    Precision = TP / (TP + FP)

    Supports:
        average='binary'
        average='macro'
    """

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if average == 'binary':

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true != 1) & (y_pred == 1))

        if tp + fp == 0:
            return 0.0

        return tp / (tp + fp)

    elif average == 'macro':

        classes = np.unique(
            np.concatenate([y_true, y_pred])
        )

        scores = []

        for cls in classes:

            tp = np.sum(
                (y_true == cls) &
                (y_pred == cls)
            )

            fp = np.sum(
                (y_true != cls) &
                (y_pred == cls)
            )

            if tp + fp == 0:
                scores.append(0.0)
            else:
                scores.append(tp / (tp + fp))

        return np.mean(scores)

    else:
        raise ValueError(
            "average must be 'binary' or 'macro'"
        )


def recall(y_true, y_pred, average='binary'):
    """
    Recall = TP / (TP + FN)

    Supports:
        average='binary'
        average='macro'
    """

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if average == 'binary':

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred != 1))

        if tp + fn == 0:
            return 0.0

        return tp / (tp + fn)

    elif average == 'macro':

        classes = np.unique(
            np.concatenate([y_true, y_pred])
        )

        scores = []

        for cls in classes:

            tp = np.sum(
                (y_true == cls) &
                (y_pred == cls)
            )

            fn = np.sum(
                (y_true == cls) &
                (y_pred != cls)
            )

            if tp + fn == 0:
                scores.append(0.0)
            else:
                scores.append(tp / (tp + fn))

        return np.mean(scores)

    else:
        raise ValueError(
            "average must be 'binary' or 'macro'"
        )


def f1_score(y_true, y_pred, average='binary'):
    """
    F1 = 2 * precision * recall / (precision + recall)
    """

    p = precision(
        y_true,
        y_pred,
        average=average
    )

    r = recall(
        y_true,
        y_pred,
        average=average
    )

    if p + r == 0:
        return 0.0

    return 2 * p * r / (p + r)


def r2_score(y_true, y_pred):
    """
    R² (coefficient of determination).

    R² = 1 - SS_res / SS_tot
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have the same length."
        )

    ss_res = np.sum(
        (y_true - y_pred) ** 2
    )

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    if ss_tot == 0:
        return 0.0

    return 1 - (ss_res / ss_tot)