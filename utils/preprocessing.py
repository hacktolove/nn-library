import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.data import (
    train_test_split,
    one_hot_encode,
    fit_categorical_encoders,
    transform_categorical
)

MAX_CATEGORY_CARDINALITY = 50

TASK_SETTINGS = {
    "Regression": {
        "output_activation": "linear",
        "loss": "mse"
    },
    "Binary Classification": {
        "output_activation": "sigmoid",
        "loss": "binary_classification"
    },
    "Multiclass Classification": {
        "output_activation": "softmax",
        "loss": "multi_class_classification"
    }
}


def encode_target(y, y_train, y_eval, y_test, task):
    """
    Task-aware target encoding shared by every dataset type
    (tabular and image).

        Regression:  numeric target, standardized.
        Binary:      exactly 2 classes, auto-detected from `y`,
                      encoded to 0/1.
        Multiclass:  2+ classes, auto-detected from `y`, one-hot
                      encoded.

    `y` is the full (pre-split) target, used only to detect the
    set of classes consistently; `y_train`/`y_eval`/`y_test` are
    the already-split targets to encode.

    Returns a dict: y_train, y_eval, y_test, y_scaler, class_labels,
    output_activation, loss_name, required_output_size.
    """

    settings = TASK_SETTINGS[task]

    output_activation = settings["output_activation"]
    loss_name = settings["loss"]

    y_scaler = None
    class_labels = None
    required_output_size = None

    if task == "Regression":

        if not np.issubdtype(y.dtype, np.number):
            raise ValueError(
                "The target column must be numeric for regression."
            )

        y_scaler = StandardScaler()

        y_train_final = y_scaler.fit_transform(
            y_train.reshape(-1, 1)
        )

        y_eval_final = y_scaler.transform(
            y_eval.reshape(-1, 1)
        )

        y_test_final = y_scaler.transform(
            y_test.reshape(-1, 1)
        )

    else:

        class_labels = np.unique(y)
        n_classes = len(class_labels)

        if task == "Binary Classification" and n_classes != 2:
            raise ValueError(
                f"Binary classification requires exactly 2 classes "
                f"in the target, but found {n_classes}: "
                f"{list(class_labels)}"
            )

        if task == "Multiclass Classification" and n_classes < 2:
            raise ValueError(
                "Multiclass classification requires at least 2 "
                "classes in the target."
            )

        label_to_index = {
            label: index
            for index, label in enumerate(class_labels)
        }

        def encode(labels):
            indices = np.array(
                [label_to_index[label] for label in labels]
            )

            if task == "Binary Classification":
                return indices.reshape(-1, 1).astype(float)

            return one_hot_encode(indices, num_classes=n_classes)

        y_train_final = encode(y_train)
        y_eval_final = encode(y_eval)
        y_test_final = encode(y_test)

        required_output_size = (
            1 if task == "Binary Classification" else n_classes
        )

    return {
        "y_train": y_train_final,
        "y_eval": y_eval_final,
        "y_test": y_test_final,
        "y_scaler": y_scaler,
        "class_labels": class_labels,
        "output_activation": output_activation,
        "loss_name": loss_name,
        "required_output_size": required_output_size
    }


def prepare_dataset(
    df, target, task,
    test_size=0.2, eval_size=0.5, random_state=42,
    max_category_cardinality=MAX_CATEGORY_CARDINALITY
):
    """
    Task-aware dataset preprocessing shared by the Gradio app and
    the config-driven script.

    Splits into train/eval/test, standardizes numeric feature
    columns, one-hot encodes categorical feature columns (fit on
    the train split only), and encodes the target according to
    the task:

        Regression:  numeric target, standardized.
        Binary:      exactly 2 classes, auto-detected from the
                      target column, encoded to 0/1.
        Multiclass:  2+ classes, auto-detected from the target
                      column, one-hot encoded.

    Returns a dict with the scaled/encoded splits plus everything
    needed to build, compile, and later predict with a model
    (scalers, encoders, class labels, required output layer size).
    """

    if task not in TASK_SETTINGS:
        raise ValueError(
            f"Unsupported task: {task}"
        )

    if target not in df.columns:
        raise ValueError(
            f"Target '{target}' was not found in the dataset.\n\n"
            f"Available columns:\n{list(df.columns)}"
        )

    X = df.drop(target, axis=1)
    y = df[target]

    # --------------------------------------------------------
    # Split feature columns into numeric vs categorical
    #
    # Numeric columns are standardized; categorical columns are
    # one-hot encoded (fit on the train split only).
    # --------------------------------------------------------

    feature_columns = list(X.columns)

    numeric_columns = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]

    categorical_columns = [
        column for column in feature_columns
        if column not in numeric_columns
    ]

    for column in categorical_columns:

        cardinality = X[column].nunique()

        if cardinality > max_category_cardinality:
            raise ValueError(
                f"Column '{column}' has {cardinality} unique values, "
                f"which is too many to one-hot encode (max "
                f"{max_category_cardinality}). It may be an identifier "
                f"column rather than a category — consider dropping it "
                f"from the dataset."
            )

    X = np.asarray(X)
    y = np.asarray(y)

    numeric_idx = [feature_columns.index(c) for c in numeric_columns]
    categorical_idx = [feature_columns.index(c) for c in categorical_columns]

    # --------------------------------------------------------
    # Split data
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    X_eval, X_test, y_eval, y_test = train_test_split(
        X_test,
        y_test,
        test_size=eval_size,
        random_state=random_state
    )

    # --------------------------------------------------------
    # Build features: one-hot encode categorical columns, then
    # scale the full feature matrix (numeric + one-hot) as one.
    # --------------------------------------------------------

    x_scaler = StandardScaler()

    cat_encoders = fit_categorical_encoders(
        pd.DataFrame(X_train[:, categorical_idx], columns=categorical_columns),
        categorical_columns
    )

    def raw_features(X_split):

        numeric_part = X_split[:, numeric_idx].astype(float)

        categorical_df = pd.DataFrame(
            X_split[:, categorical_idx],
            columns=categorical_columns
        )

        categorical_part = transform_categorical(
            categorical_df,
            categorical_columns,
            cat_encoders
        )

        return np.hstack([numeric_part, categorical_part])

    X_train_scaled = x_scaler.fit_transform(raw_features(X_train))
    X_eval_scaled = x_scaler.transform(raw_features(X_eval))
    X_test_scaled = x_scaler.transform(raw_features(X_test))

    # --------------------------------------------------------
    # Prepare y based on task
    # --------------------------------------------------------

    target_result = encode_target(y, y_train, y_eval, y_test, task)

    return {
        "input_mode": "tabular",
        "X_train": X_train_scaled,
        "X_eval": X_eval_scaled,
        "X_test": X_test_scaled,
        "x_scaler": x_scaler,
        "cat_encoders": cat_encoders,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        **target_result
    }


def prepare_image_dataset(
    X, y, task,
    test_size=0.2, eval_size=0.5, random_state=42
):
    """
    Task-aware preprocessing for a flattened-image dataset (see
    utils.image_dataset_loader.load_image_folder), shared by the
    Gradio app and the config-driven script.

    `X` is raw pixel values in [0, 255] with shape
    (n_samples, flattened_pixel_count); `y` is the array of class
    labels. Splits into train/eval/test, normalizes pixels to
    [0, 1], and encodes the target (Binary or Multiclass
    Classification only — image regression isn't supported).

    Returns a dict shaped like prepare_dataset()'s, minus the
    tabular-only fields (feature/numeric/categorical columns).
    """

    if task == "Regression":
        raise ValueError(
            "Image datasets only support Binary Classification or "
            "Multiclass Classification, not Regression."
        )

    if task not in TASK_SETTINGS:
        raise ValueError(
            f"Unsupported task: {task}"
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    X_eval, X_test, y_eval, y_test = train_test_split(
        X_test,
        y_test,
        test_size=eval_size,
        random_state=random_state
    )

    # --------------------------------------------------------
    # Normalize pixels to [0, 1]
    # --------------------------------------------------------

    X_train_scaled = X_train / 255.0
    X_eval_scaled = X_eval / 255.0
    X_test_scaled = X_test / 255.0

    # --------------------------------------------------------
    # Prepare y based on task
    # --------------------------------------------------------

    target_result = encode_target(y, y_train, y_eval, y_test, task)

    return {
        "input_mode": "image",
        "X_train": X_train_scaled,
        "X_eval": X_eval_scaled,
        "X_test": X_test_scaled,
        **target_result
    }


def prepare_idx_dataset(
    X_train_raw, y_train_raw, X_test_raw, y_test_raw, task,
    eval_size=0.1, random_state=42
):
    """
    Task-aware preprocessing for an MNIST-style IDX dataset (see
    utils.idx_dataset_loader.load_idx_dataset), which already
    ships with separate train/test portions.

    An eval split is carved out of the train portion only; the
    provided test portion is used as-is (not re-split). Pixels
    are normalized to [0, 1]. Binary or Multiclass Classification
    only — image regression isn't supported.

    Returns a dict shaped like prepare_image_dataset()'s.
    """

    if task == "Regression":
        raise ValueError(
            "IDX image datasets only support Binary Classification or "
            "Multiclass Classification, not Regression."
        )

    if task not in TASK_SETTINGS:
        raise ValueError(
            f"Unsupported task: {task}"
        )

    X_train_raw = np.asarray(X_train_raw, dtype=np.float32)
    X_test_raw = np.asarray(X_test_raw, dtype=np.float32)
    y_train_raw = np.asarray(y_train_raw)
    y_test_raw = np.asarray(y_test_raw)

    X_train, X_eval, y_train, y_eval = train_test_split(
        X_train_raw,
        y_train_raw,
        test_size=eval_size,
        random_state=random_state
    )

    # --------------------------------------------------------
    # Normalize pixels to [0, 1]
    # --------------------------------------------------------

    X_train_scaled = X_train / 255.0
    X_eval_scaled = X_eval / 255.0
    X_test_scaled = X_test_raw / 255.0

    # --------------------------------------------------------
    # Prepare y based on task
    #
    # Detect classes across both train and test labels, in case
    # a class only appears in one of the two.
    # --------------------------------------------------------

    y_all = np.concatenate([y_train_raw, y_test_raw])

    target_result = encode_target(
        y_all, y_train, y_eval, y_test_raw, task
    )

    return {
        "input_mode": "image",
        "X_train": X_train_scaled,
        "X_eval": X_eval_scaled,
        "X_test": X_test_scaled,
        **target_result
    }
