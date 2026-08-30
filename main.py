import argparse
import logging

from core.network import MLP

from utils.config_loader import load_config
from utils.dataset_loader import DatasetLoader
from utils.image_dataset_loader import load_image_folder
from utils.idx_dataset_loader import load_idx_dataset
from utils.preprocessing import (
    prepare_dataset,
    prepare_image_dataset,
    prepare_idx_dataset
)

from regularization.L1_L2 import L1, L2
from optimizers.optimizers import Adam, RMSprop
from optimizers.scheduler import StepDecay, ExponentialDecay, Constant

logger = logging.getLogger(__name__)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train a neural network from a YAML config file."
    )

    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="Path to the YAML config file (default: config.yaml)"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override training.epochs from the config file"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training.batch_size from the config file"
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override optimizer.learning_rate from the config file"
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)"
    )

    return parser.parse_args()


def load_data(dataset_config):
    """
    Load and preprocess the dataset described by `dataset_config`,
    dispatching on `dataset.type` (shared with the Gradio app).
    """

    dataset_type = dataset_config.get("type", "tabular")

    if dataset_type == "idx_url":

        logger.info(
            "Loading IDX dataset from URLs (cached under cache/idx_datasets/)"
        )

        X_train_raw, y_train_raw, X_test_raw, y_test_raw, _, _ = load_idx_dataset(
            dataset_config["train_images_url"],
            dataset_config["train_labels_url"],
            dataset_config["test_images_url"],
            dataset_config["test_labels_url"]
        )

        return prepare_idx_dataset(
            X_train_raw,
            y_train_raw,
            X_test_raw,
            y_test_raw,
            dataset_config["task"],
            eval_size=dataset_config.get("eval_size", 0.1),
            random_state=dataset_config.get("random_state", 42)
        )

    if dataset_type == "image_folder":

        logger.info(
            "Loading image folder dataset from '%s'",
            dataset_config["image_folder_path"]
        )

        X_raw, y_raw = load_image_folder(
            dataset_config["image_folder_path"],
            image_size=tuple(dataset_config.get("image_size", [32, 32])),
            color_mode=dataset_config.get("color_mode", "L")
        )

        return prepare_image_dataset(
            X_raw,
            y_raw,
            dataset_config["task"],
            test_size=dataset_config.get("test_size", 0.2),
            eval_size=dataset_config.get("eval_size", 0.5),
            random_state=dataset_config.get("random_state", 42)
        )

    logger.info(
        "Loading tabular dataset from '%s'", dataset_config["url"]
    )

    df = DatasetLoader(dataset_config["url"]).load()

    return prepare_dataset(
        df,
        dataset_config["target"],
        dataset_config["task"],
        test_size=dataset_config["test_size"],
        eval_size=dataset_config["eval_size"],
        random_state=dataset_config["random_state"]
    )


def build_regularization(regularization_config):

    name = regularization_config.get("name")

    if name == "l1":
        return L1(regularization_config["lambda"])

    if name == "l2":
        return L2(regularization_config["lambda"])

    return None


def build_scheduler(scheduler_config, learning_rate):

    name = scheduler_config["name"]

    if name == "constant":
        return Constant(learning_rate=learning_rate)

    if name == "step":
        return StepDecay(
            learning_rate=learning_rate,
            drop_rate=scheduler_config["drop_rate"],
            step_size=scheduler_config["step_size"]
        )

    if name == "exponential":
        return ExponentialDecay(
            learning_rate=learning_rate,
            decay_rate=scheduler_config["decay_rate"]
        )

    raise ValueError(f"Unsupported scheduler: {name}")


def build_optimizer(optimizer_config):

    name = optimizer_config["name"]
    learning_rate = optimizer_config["learning_rate"]

    if name == "adam":
        return Adam(learning_rate=learning_rate)

    if name == "rmsprop":
        return RMSprop(learning_rate=learning_rate)

    raise ValueError(f"Unsupported optimizer: {name}")


def run(args):

    logger.info("Loading config from '%s'", args.config)
    config = load_config(args.config)

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    optimizer_config = config["optimizer"]
    regularization_config = config["regularization"]
    scheduler_config = config["scheduler"]

    if args.epochs is not None:
        training_config["epochs"] = args.epochs

    if args.batch_size is not None:
        training_config["batch_size"] = args.batch_size

    if args.learning_rate is not None:
        optimizer_config["learning_rate"] = args.learning_rate

    # --------------------------------------------------------
    # Load dataset and preprocess (shared with the Gradio app)
    # --------------------------------------------------------

    prepared = load_data(dataset_config)

    X_train_scaled = prepared["X_train"]
    y_train_scaled = prepared["y_train"]

    X_eval_scaled = prepared["X_eval"]
    y_eval_scaled = prepared["y_eval"]

    output_activation = prepared["output_activation"]
    loss_name = prepared["loss_name"]
    required_output_size = prepared["required_output_size"]

    if required_output_size is not None and model_config["layers"][-1] != required_output_size:
        raise ValueError(
            f"{dataset_config['task']} needs the last layer size to be "
            f"{required_output_size} (detected classes: "
            f"{list(prepared['class_labels'])}), but got "
            f"{model_config['layers'][-1]}."
        )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    net = MLP(
        layers_design=model_config["layers"],
        inputs_count=X_train_scaled.shape[1],
        hidden_activation=model_config["hidden_activation"],
        output_activation=output_activation,
        dropout_rate=model_config["dropout_rate"],
        weight_init=model_config.get("weight_init", "auto")
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    net.compile(
        loss=loss_name,
        optimizer=build_optimizer(optimizer_config),
        regularization=build_regularization(regularization_config),
        scheduler=build_scheduler(scheduler_config, optimizer_config["learning_rate"])
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    logger.info(
        "Training for %d epochs (batch size %d)",
        training_config["epochs"], training_config["batch_size"]
    )

    net.fit(
        X_train_scaled,
        y_train_scaled,
        epochs=training_config["epochs"],
        batch_size=training_config["batch_size"]
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = net.evaluate(
        X_eval_scaled,
        y_eval_scaled
    )

    logger.info("=" * 70)
    logger.info("Evaluation results: %s", results)
    logger.info("=" * 70)


def main():

    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    try:
        run(args)

    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s: %s", type(error).__name__, error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
