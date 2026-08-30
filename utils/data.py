import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.

    Args:
        X: Input features, shape (n_samples, n_features)
        y: Targets, shape (n_samples,) or (n_samples, n_outputs)
        test_size: Fraction of data used for testing.
        random_state: Random seed.

    Returns:
        X_train, X_test, y_train, y_test
    """

    X = np.asarray(X)
    y = np.asarray(y)


    rng = np.random.default_rng(random_state)

    n_samples = len(X)

    # Shuffle indices
    indices = rng.permutation(n_samples)

    test_count = int(n_samples * test_size)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices]
    )


def normalize(X, axis=0):
    """
    Standardize X using mean and standard deviation.

    Formula:
        X_normalized = (X - mean) / std

    axis=0:
        Normalize each feature/column independently.

    axis=1:
        Normalize each sample/row independently.

    Returns:
        X_normalized, mean, std
    """

    X = np.asarray(X, dtype=float)

    mean = np.mean(X, axis=axis, keepdims=True)
    std = np.std(X, axis=axis, keepdims=True)

    # Prevent division by zero for constant features
    std = np.where(std == 0, 1, std)

    X_normalized = (X - mean) / std

    return X_normalized, mean, std


def one_hot_encode(y, num_classes=None):
    """
    Convert class labels into one-hot encoded vectors.

    Example:
        y = [0, 2, 1]

        returns:
        [[1, 0, 0],
         [0, 0, 1],
         [0, 1, 0]]
    """

    y = np.asarray(y)

    # Convert shape (n, 1) -> (n,)
    y = y.reshape(-1)

    if num_classes is None:
        num_classes = int(np.max(y)) + 1

    if np.any(y < 0) or np.any(y >= num_classes):
        raise ValueError(
            "Class labels must be between 0 and num_classes - 1."
        )

    encoded = np.zeros(
        (len(y), num_classes),
        dtype=float
    )

    encoded[np.arange(len(y)), y.astype(int)] = 1.0

    return encoded


def fit_categorical_encoders(df, columns):
    """
    Learn a value -> index mapping for each categorical column,
    to be one-hot encoded later via one_hot_encode(). Fit on the
    training split only, then reuse the mapping for eval/test.
    """

    encoders = {}

    for column in columns:

        categories = np.unique(
            df[column].astype(str)
        )

        encoders[column] = {
            value: index
            for index, value in enumerate(categories)
        }

    return encoders


def transform_categorical(df, columns, encoders):
    """
    One-hot encode categorical columns using encoders fitted with
    fit_categorical_encoders(). A category not seen during fitting
    is encoded as an all-zero block instead of raising.
    """

    n_samples = len(df)
    blocks = []

    for column in columns:

        mapping = encoders[column]
        num_classes = len(mapping)

        raw_values = df[column].astype(str).to_numpy()

        indices = np.array([
            mapping.get(value, -1)
            for value in raw_values
        ])

        unseen = indices == -1

        # Placeholder so one_hot_encode doesn't reject the index;
        # the row is zeroed out right after.
        safe_indices = np.where(unseen, 0, indices)

        block = one_hot_encode(safe_indices, num_classes=num_classes)
        block[unseen] = 0.0

        blocks.append(block)

    if not blocks:
        return np.empty((n_samples, 0))

    return np.hstack(blocks)


class BatchGenerator:

    def __init__(self, X, y, batch_size=32, shuffle=True):

        self.X = np.asarray(X)
        self.y = np.asarray(y)

        self.batch_size = batch_size
        self.shuffle = shuffle

        if len(self.X) != len(self.y):
            raise ValueError(
                "X and y must have the same number of samples."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than 0."
            )

    def __iter__(self):

        n_samples = len(self.X)

        if self.shuffle:
            indices = np.random.permutation(n_samples)
        else:
            indices = np.arange(n_samples)

        for start in range(0, n_samples, self.batch_size):

            end = start + self.batch_size

            batch_indices = indices[start:end]

            X_batch = self.X[batch_indices]
            y_batch = self.y[batch_indices]

            yield X_batch, y_batch

    def __len__(self):
        """
        Number of batches.
        """

        return int(
            np.ceil(len(self.X) / self.batch_size)
        )