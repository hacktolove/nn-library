import argparse
import logging
import os

import gradio as gr
import numpy as np
import pandas as pd

from core.network import MLP
from utils.dataset_loader import DatasetLoader
from utils.data import transform_categorical
from utils.preprocessing import (
    prepare_dataset,
    prepare_image_dataset,
    prepare_idx_dataset,
    TASK_SETTINGS
)
from utils.image_dataset_loader import (
    load_image_folder,
    preprocess_single_image,
    COLOR_MODES
)
from utils.idx_dataset_loader import load_idx_dataset

from optimizers.optimizers import SGD, Adam, RMSprop
from regularization.L1_L2 import L1, L2
from optimizers.scheduler import (
    Constant,
    StepDecay,
    ExponentialDecay
)

from plots import (
    plot_loss_curve,
    plot_regression_diagnostics,
    plot_confusion_matrix
)


# ============================================================
# Global State
# ============================================================

model = None

current_task = None

x_scaler = None
y_scaler = None
cat_encoders = None

class_labels = None

X_eval_scaled = None
y_eval_scaled = None

evaluation_results = None


# ============================================================
# Task settings
# ============================================================

PLOTS_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__), "plots", "output"
)


# ============================================================
# Optimizer
# ============================================================

def create_optimizer(name, learning_rate):

    learning_rate = float(learning_rate)

    if name == "SGD":
        return SGD(
            learning_rate=learning_rate
        )

    elif name == "Adam":
        return Adam(
            learning_rate=learning_rate
        )

    elif name == "RMSprop":
        return RMSprop(
            learning_rate=learning_rate
        )

    raise ValueError(
        f"Unsupported optimizer: {name}"
    )


# ============================================================
# Scheduler
# ============================================================

def create_scheduler(
    name, learning_rate,
    step_decay_rate=0.5, step_decay_size=10,
    exp_decay_rate=0.99
):

    learning_rate = float(learning_rate)

    if name == "Constant":

        return Constant(
            learning_rate=learning_rate
        )

    elif name == "StepDecay":

        step_decay_rate = float(step_decay_rate)
        step_decay_size = int(step_decay_size)

        if not (0.0 < step_decay_rate < 1.0):
            raise ValueError(
                "StepDecay Drop Rate must be between 0 and 1 (exclusive)."
            )

        if step_decay_size <= 0:
            raise ValueError(
                "StepDecay Step Size must be greater than zero."
            )

        return StepDecay(
            learning_rate=learning_rate,
            drop_rate=step_decay_rate,
            step_size=step_decay_size
        )

    elif name == "ExponentialDecay":

        exp_decay_rate = float(exp_decay_rate)

        if not (0.0 < exp_decay_rate < 1.0):
            raise ValueError(
                "ExponentialDecay Decay Rate must be between 0 and 1 (exclusive)."
            )

        return ExponentialDecay(
            learning_rate=learning_rate,
            decay_rate=exp_decay_rate
        )

    raise ValueError(
        f"Unsupported scheduler: {name}"
    )


# ============================================================
# Regularization
# ============================================================

def create_regularization(name, lambda_param):

    if name == "None":
        return None

    lambda_param = float(lambda_param)

    if name == "L1":

        return L1(lambda_param)

    elif name == "L2":

        return L2(lambda_param)

    raise ValueError(
        f"Unsupported regularization: {name}"
    )


# ============================================================
# Load Dataset
# ============================================================

def load_dataset(dataset_path):

    if dataset_path is None:
        raise ValueError(
            "Please upload a CSV dataset."
        )

    loader = DatasetLoader(dataset_path)

    return loader.load()


# ============================================================
# Format Evaluation Results
# ============================================================

RESULT_LABELS = [
    ("loss", "Loss"),
    ("r2", "R² Score"),
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1 Score")
]


def format_evaluation_results(results):

    lines = []

    for key, label in RESULT_LABELS:
        if key in results:
            lines.append(f"{label}: {float(results[key]):.4f}")

    if "confusion_matrix" in results:

        matrix = np.asarray(results["confusion_matrix"])
        width = max(len(str(v)) for v in matrix.flatten())

        lines.append("")
        lines.append("Confusion Matrix (rows = actual, columns = predicted):")

        for row in matrix:
            lines.append(
                "  " + "  ".join(str(v).rjust(width) for v in row)
            )

    return "\n".join(lines)


# ============================================================
# Train Model
# ============================================================

def train_model(
    dataset_path,
    dataset_type,
    task,
    target,
    image_folder_path,
    image_width,
    image_height,
    color_mode,
    train_images_url,
    train_labels_url,
    test_images_url,
    test_labels_url,
    layers,
    epochs,
    batch_size,
    dropout_enabled,
    dropout_rate,
    weight_init,
    optimizer_name,
    learning_rate,
    regularization_name,
    lambda_param,
    scheduler_name,
    step_decay_rate,
    step_decay_size,
    exp_decay_rate
):

    global model
    global current_task
    global x_scaler
    global y_scaler
    global cat_encoders
    global class_labels
    global X_eval_scaled
    global y_eval_scaled
    global evaluation_results

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if task not in TASK_SETTINGS:
        raise ValueError(
            f"Unsupported task: {task}"
        )

    current_task = task

    # --------------------------------------------------------
    # Load dataset and preprocess (shared with main.py)
    # --------------------------------------------------------

    if dataset_type == "Image Folder":

        image_size = (int(image_width), int(image_height))

        X_raw, y_raw = load_image_folder(
            image_folder_path,
            image_size=image_size,
            color_mode=COLOR_MODES[color_mode]
        )

        prepared = prepare_image_dataset(
            X_raw,
            y_raw,
            task,
            test_size=0.2,
            eval_size=0.5,
            random_state=42
        )

        prepared["image_size"] = image_size
        prepared["color_mode"] = COLOR_MODES[color_mode]

    elif dataset_type == "IDX URL (e.g. MNIST)":

        X_train_raw, y_train_raw, X_test_raw, y_test_raw, image_size, color_mode_code = load_idx_dataset(
            train_images_url,
            train_labels_url,
            test_images_url,
            test_labels_url
        )

        prepared = prepare_idx_dataset(
            X_train_raw,
            y_train_raw,
            X_test_raw,
            y_test_raw,
            task,
            eval_size=0.1,
            random_state=42
        )

        prepared["image_size"] = image_size
        prepared["color_mode"] = color_mode_code

    else:

        if dataset_path is None:
            raise ValueError(
                "Please upload a CSV dataset."
            )

        if not target:
            raise ValueError(
                "Please enter the target column."
            )

        df = load_dataset(dataset_path)

        prepared = prepare_dataset(
            df,
            target,
            task,
            test_size=0.2,
            eval_size=0.5,
            random_state=42
        )

    X_train_scaled = prepared["X_train"]
    y_train_final = prepared["y_train"]

    x_scaler = prepared.get("x_scaler")
    y_scaler = prepared["y_scaler"]
    cat_encoders = prepared.get("cat_encoders")
    class_labels = prepared["class_labels"]

    output_activation = prepared["output_activation"]
    loss_name = prepared["loss_name"]
    required_output_size = prepared["required_output_size"]

    # --------------------------------------------------------
    # Store evaluation data
    # --------------------------------------------------------

    X_eval_scaled = prepared["X_eval"]
    y_eval_scaled = prepared["y_eval"]

    # --------------------------------------------------------
    # Parse layer architecture
    # --------------------------------------------------------

    try:

        layers = [
            int(x.strip())
            for x in layers.split(",")
        ]

    except ValueError:

        raise ValueError(
            "Layers must look like: 8,16,8,1"
        )

    if len(layers) == 0:
        raise ValueError(
            "Please provide at least one layer."
        )

    if any(size <= 0 for size in layers):
        raise ValueError(
            "Layer sizes must be greater than zero."
        )

    if required_output_size is not None and layers[-1] != required_output_size:
        raise ValueError(
            f"{task} needs the last layer size to be "
            f"{required_output_size} (detected classes: "
            f"{list(class_labels)}), but got {layers[-1]}."
        )

    # --------------------------------------------------------
    # Dropout
    # --------------------------------------------------------

    if dropout_enabled == "Yes":

        dropout_rate = float(dropout_rate)

        if not (0.0 < dropout_rate < 1.0):
            raise ValueError(
                "Dropout Rate must be between 0 and 1 (exclusive)."
            )

    else:
        dropout_rate = 0.0

    # --------------------------------------------------------
    # Create Model
    # --------------------------------------------------------

    model = MLP(
        layers_design=layers,
        inputs_count=X_train_scaled.shape[1],
        output_activation=output_activation,
        dropout_rate=dropout_rate,
        weight_init=weight_init.lower()
    )

    # --------------------------------------------------------
    # Create Optimizer
    # --------------------------------------------------------

    optimizer = create_optimizer(
        optimizer_name,
        learning_rate
    )

    # --------------------------------------------------------
    # Create Regularization
    # --------------------------------------------------------

    regularization = create_regularization(
        regularization_name,
        lambda_param
    )

    # --------------------------------------------------------
    # Create Scheduler
    # --------------------------------------------------------

    scheduler = create_scheduler(
        scheduler_name,
        learning_rate,
        step_decay_rate,
        step_decay_size,
        exp_decay_rate
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(
        loss=loss_name,
        optimizer=optimizer,
        regularization=regularization,
        scheduler=scheduler
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    history = model.fit(
        X_train_scaled,
        y_train_final,
        epochs=int(epochs),
        batch_size=int(batch_size)
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = model.evaluate(
        X_eval_scaled,
        y_eval_scaled
    )

    evaluation_results = results

    # --------------------------------------------------------
    # Convert History
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    # --------------------------------------------------------
    # Feature schema for the Prediction tab
    # --------------------------------------------------------

    if prepared["input_mode"] == "image":

        feature_schema = {
            "input_mode": "image",
            "image_size": prepared["image_size"],
            "color_mode": prepared["color_mode"]
        }

    else:

        feature_schema = {
            "input_mode": "tabular",
            "feature_columns": prepared["feature_columns"],
            "numeric_columns": prepared["numeric_columns"],
            "categorical_columns": prepared["categorical_columns"],
            "categorical_choices": {
                column: list(cat_encoders[column].keys())
                for column in prepared["categorical_columns"]
            }
        }

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    loss_plot = plot_loss_curve(
        history_df,
        save_path=os.path.join(PLOTS_OUTPUT_DIR, "loss_curve.png")
    )

    if task == "Regression":

        y_pred_eval = model.predict(X_eval_scaled)

        y_true_orig = y_scaler.inverse_transform(y_eval_scaled)
        y_pred_orig = y_scaler.inverse_transform(y_pred_eval)

        diagnostic_plot = plot_regression_diagnostics(
            y_true_orig,
            y_pred_orig,
            save_path=os.path.join(
                PLOTS_OUTPUT_DIR, "predicted_vs_actual.png"
            )
        )

    else:

        diagnostic_plot = plot_confusion_matrix(
            results["confusion_matrix"],
            class_labels,
            save_path=os.path.join(
                PLOTS_OUTPUT_DIR, "confusion_matrix.png"
            )
        )

    return (
        history_df,
        format_evaluation_results(results),
        feature_schema,
        loss_plot,
        diagnostic_plot
    )


# ============================================================
# Generic Prediction
# ============================================================

def decode_prediction(y_pred):

    global current_task
    global y_scaler
    global class_labels

    if current_task == "Regression":

        value = y_scaler.inverse_transform(y_pred)[0][0]

        return f"Predicted value: {value:.4f}"

    if current_task == "Binary Classification":

        probability = float(y_pred[0][0])
        predicted_index = int(probability >= 0.5)
        confidence = probability if predicted_index == 1 else 1 - probability
        label = class_labels[predicted_index]

        return f"Predicted class: {label} (confidence: {confidence:.2%})"

    # Multiclass Classification
    probabilities = y_pred[0]
    predicted_index = int(np.argmax(probabilities))
    label = class_labels[predicted_index]
    confidence = float(probabilities[predicted_index])

    return f"Predicted class: {label} (confidence: {confidence:.2%})"


def predict_from_features(schema, values):

    global model
    global x_scaler
    global cat_encoders

    if model is None:
        raise ValueError(
            "Please train a model first."
        )

    row = dict(zip(schema["feature_columns"], values))

    # --------------------------------------------------------
    # Build the raw feature vector (numeric + one-hot), then
    # scale it as a whole, matching training-time preprocessing.
    # --------------------------------------------------------

    numeric_part = np.array([[
        float(row[column])
        for column in schema["numeric_columns"]
    ]]) if schema["numeric_columns"] else np.empty((1, 0))

    categorical_df = pd.DataFrame(
        [[row[column] for column in schema["categorical_columns"]]],
        columns=schema["categorical_columns"]
    )

    categorical_part = transform_categorical(
        categorical_df,
        schema["categorical_columns"],
        cat_encoders
    )

    X_input = x_scaler.transform(
        np.hstack([numeric_part, categorical_part])
    )

    return decode_prediction(model.predict(X_input))


def predict_from_image(schema, pil_image):

    global model

    if model is None:
        raise ValueError(
            "Please train a model first."
        )

    if pil_image is None:
        raise ValueError(
            "Please upload an image."
        )

    X_input = preprocess_single_image(
        pil_image,
        image_size=schema["image_size"],
        color_mode=schema["color_mode"]
    )

    return decode_prediction(model.predict(X_input))


# ============================================================
# Gradio UI
# ============================================================

with gr.Blocks(
    title="Neural Network Trainer"
) as app:

    gr.Markdown(
        """
        # 🧠 Neural Network Trainer

        Train your NumPy neural network using your own dataset.

        Upload a CSV, select the target column, configure the
        model, optimizer, regularization and learning-rate
        scheduler, then train the network.
        """
    )

    feature_schema_state = gr.State(None)

    # ========================================================
    # Training Tab
    # ========================================================

    with gr.Tab("Training"):

        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        gr.Markdown(
            "## 📂 Dataset"
        )

        dataset_type = gr.Radio(
            label="Dataset Type",
            choices=["Tabular (CSV)", "Image Folder", "IDX URL (e.g. MNIST)"],
            value="Tabular (CSV)"
        )

        task_input = gr.Dropdown(
            label="Task",
            choices=[
                "Regression",
                "Binary Classification",
                "Multiclass Classification"
            ],
            value="Regression",
            info="Image Folder / IDX URL datasets only support Binary/Multiclass Classification"
        )

        with gr.Group(visible=True) as tabular_group:

            with gr.Row():

                dataset_file = gr.File(
                    label="Upload Dataset",
                    file_types=[".csv"],
                    type="filepath"
                )

                target = gr.Textbox(
                    label="Target Column",
                    value="charges",
                    placeholder="Example: charges",
                    info=(
                        "Regression: a numeric column to predict. "
                        "Classification: classes are auto-detected from "
                        "this column's unique values."
                    )
                )

        with gr.Group(visible=False) as image_group:

            image_folder_path = gr.Textbox(
                label="Image Folder Path",
                placeholder="cleaned_datasets/images",
                info=(
                    "Folder containing one subfolder per class "
                    "(subfolder name = class label)."
                )
            )

            with gr.Row():

                image_width = gr.Number(
                    label="Image Width",
                    value=32,
                    precision=0
                )

                image_height = gr.Number(
                    label="Image Height",
                    value=32,
                    precision=0
                )

                color_mode = gr.Dropdown(
                    label="Color Mode",
                    choices=list(COLOR_MODES.keys()),
                    value="Grayscale"
                )

        with gr.Group(visible=False) as idx_group:

            gr.Markdown(
                "One URL each for train/test images and labels "
                "(gzip-compressed IDX ubyte files, MNIST-style). "
                "Downloads are cached under `cache/idx_datasets/`."
            )

            with gr.Row():

                train_images_url = gr.Textbox(
                    label="Train Images URL",
                    value="https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz"
                )

                train_labels_url = gr.Textbox(
                    label="Train Labels URL",
                    value="https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz"
                )

            with gr.Row():

                test_images_url = gr.Textbox(
                    label="Test Images URL",
                    value="https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz"
                )

                test_labels_url = gr.Textbox(
                    label="Test Labels URL",
                    value="https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz"
                )

        dataset_type.change(
            fn=lambda selected: (
                gr.update(visible=selected == "Tabular (CSV)"),
                gr.update(visible=selected == "Image Folder"),
                gr.update(visible=selected == "IDX URL (e.g. MNIST)")
            ),
            inputs=dataset_type,
            outputs=[tabular_group, image_group, idx_group]
        )

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        gr.Markdown(
            "## 🧠 Model"
        )

        with gr.Row():

            layers = gr.Textbox(
                label="Layers",
                value="8,16,8,1",
                info="Example: 8,16,8,1"
            )

            epochs = gr.Number(
                label="Epochs",
                value=500,
                precision=0
            )

            batch_size = gr.Number(
                label="Batch Size",
                value=32,
                precision=0
            )

        with gr.Row():

            dropout_enabled = gr.Radio(
                label="Dropout",
                choices=["No", "Yes"],
                value="No"
            )

            dropout_rate = gr.Number(
                label="Dropout Rate",
                value=0.2,
                info="Applied between hidden layers only, ignored if Dropout is No"
            )

            weight_init = gr.Dropdown(
                label="Weight Initialization",
                choices=["Auto", "Xavier", "He"],
                value="Auto",
                info="Auto: He for ReLU hidden layers, Xavier otherwise"
            )

        # ----------------------------------------------------
        # Optimizer
        # ----------------------------------------------------

        gr.Markdown(
            "## ⚡ Optimizer"
        )

        with gr.Row():

            optimizer_name = gr.Dropdown(
                label="Optimizer",
                choices=[
                    "SGD",
                    "Adam",
                    "RMSprop"
                ],
                value="Adam"
            )

            learning_rate = gr.Number(
                label="Learning Rate",
                value=0.001
            )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        gr.Markdown(
            "## 📉 Learning Rate Scheduler"
        )

        scheduler_name = gr.Dropdown(
            label="Scheduler",
            choices=[
                "Constant",
                "StepDecay",
                "ExponentialDecay"
            ],
            value="Constant"
        )

        with gr.Row():

            step_decay_rate = gr.Number(
                label="StepDecay: Drop Rate",
                value=0.5,
                info="Factor the LR is multiplied by at each step. Ignored unless Scheduler is StepDecay."
            )

            step_decay_size = gr.Number(
                label="StepDecay: Step Size",
                value=10,
                precision=0,
                info="Number of epochs between drops. Ignored unless Scheduler is StepDecay."
            )

            exp_decay_rate = gr.Number(
                label="ExponentialDecay: Decay Rate",
                value=0.99,
                info="LR is multiplied by this every epoch. Ignored unless Scheduler is ExponentialDecay."
            )

        # ----------------------------------------------------
        # Regularization
        # ----------------------------------------------------

        gr.Markdown(
            "## 🛡️ Regularization"
        )

        with gr.Row():

            regularization_name = gr.Dropdown(
                label="Regularization",
                choices=[
                    "None",
                    "L1",
                    "L2"
                ],
                value="L2"
            )

            lambda_param = gr.Number(
                label="Lambda",
                value=0.01
            )

        # ----------------------------------------------------
        # Train Button
        # ----------------------------------------------------

        train_button = gr.Button(
            "🚀 Train Model",
            variant="primary"
        )

        # ----------------------------------------------------
        # Training History
        # ----------------------------------------------------

        gr.Markdown(
            "## 📊 Training History"
        )

        history_output = gr.Dataframe(
            label="History",
            interactive=False
        )

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        gr.Markdown(
            "## 📈 Evaluation"
        )

        evaluation_output = gr.Textbox(
            label="Evaluation Results",
            interactive=False,
            lines=8
        )

        # ----------------------------------------------------
        # Plots
        # ----------------------------------------------------

        gr.Markdown(
            "## 📉 Plots"
        )

        with gr.Row():

            loss_plot_output = gr.Plot(
                label="Loss Curve"
            )

            diagnostic_plot_output = gr.Plot(
                label="Predicted vs Actual / Confusion Matrix"
            )

        # ----------------------------------------------------
        # Train Event
        # ----------------------------------------------------

        train_button.click(
            fn=train_model,

            inputs=[
                dataset_file,
                dataset_type,
                task_input,
                target,
                image_folder_path,
                image_width,
                image_height,
                color_mode,
                train_images_url,
                train_labels_url,
                test_images_url,
                test_labels_url,
                layers,
                epochs,
                batch_size,
                dropout_enabled,
                dropout_rate,
                weight_init,
                optimizer_name,
                learning_rate,
                regularization_name,
                lambda_param,
                scheduler_name,
                step_decay_rate,
                step_decay_size,
                exp_decay_rate
            ],

            outputs=[
                history_output,
                evaluation_output,
                feature_schema_state,
                loss_plot_output,
                diagnostic_plot_output
            ]
        )

    # ========================================================
    # Prediction Tab
    # ========================================================

    with gr.Tab("Prediction"):

        gr.Markdown(
            """
            ## 🔮 Prediction

            Inputs below are generated from the feature columns of
            the last trained model. Train a model in the
            **Training** tab first.
            """
        )

        @gr.render(inputs=feature_schema_state)
        def render_prediction_form(schema):

            if schema is None:
                gr.Markdown("_No trained model yet._")
                return

            if schema["input_mode"] == "image":

                image_input = gr.Image(
                    label="Image",
                    type="pil"
                )

                predict_button = gr.Button(
                    "🔮 Predict",
                    variant="primary"
                )

                prediction_output = gr.Textbox(
                    label="Prediction",
                    interactive=False
                )

                def run_image_prediction(pil_image):
                    return predict_from_image(schema, pil_image)

                predict_button.click(
                    fn=run_image_prediction,
                    inputs=image_input,
                    outputs=prediction_output
                )

                return

            input_components = []

            for column in schema["feature_columns"]:

                if column in schema["numeric_columns"]:

                    component = gr.Number(
                        label=column,
                        value=0
                    )

                else:

                    choices = schema["categorical_choices"][column]

                    component = gr.Dropdown(
                        label=column,
                        choices=choices,
                        value=choices[0] if choices else None
                    )

                input_components.append(component)

            predict_button = gr.Button(
                "🔮 Predict",
                variant="primary"
            )

            prediction_output = gr.Textbox(
                label="Prediction",
                interactive=False
            )

            def run_prediction(*values):
                return predict_from_features(schema, values)

            predict_button.click(
                fn=run_prediction,
                inputs=input_components,
                outputs=prediction_output
            )


# ============================================================
# Launch
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Launch the Neural Network Trainer Gradio app."
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the server to (default: 127.0.0.1)"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind the server to (default: auto-select)"
    )

    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link"
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    # Quiet noisy third-party request logs (Gradio's own telemetry
    # pings, etc.) so INFO-level output stays about training.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share
    )
