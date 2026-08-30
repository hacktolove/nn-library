# NN Library

A neural network library built from scratch in NumPy — no TensorFlow, no PyTorch. Includes a Gradio web app for training and evaluating models on CSV or image folder datasets.

## Demo

A walkthrough of the Gradio app: loading a dataset, configuring and training a model, and running predictions.

<video src="https://github.com/hacktolove/nn-library/raw/main/demo.mp4" controls muted playsinline width="100%"></video>

> If the player doesn't load, [watch `demo.mp4` directly](https://github.com/hacktolove/nn-library/raw/main/demo.mp4).

## Features

- **Core network**: dense layers, forward/backward propagation, Xavier/He weight initialization, dropout.
- **Tasks**: Regression, Binary Classification, Multiclass Classification — selectable per run.
- **Activations**: linear, sigmoid, relu, tanh, softmax.
- **Losses**: MSE, binary cross-entropy, categorical cross-entropy.
- **Optimizers**: SGD, Adam, RMSprop.
- **LR schedulers**: Constant, StepDecay (configurable drop rate / step size), ExponentialDecay (configurable decay rate).
- **Regularization**: L1, L2 (applied directly to gradients during the weight update).
- **Tabular data**: automatic numeric scaling (`StandardScaler`) and categorical one-hot encoding, fit on the train split and reused for eval/test/prediction. A cardinality guard rejects likely-identifier columns.
- **Image datasets**: point at a folder laid out as one subfolder per class, *or* give 4 URLs to an MNIST-style gzip-compressed IDX dataset (auto-downloaded and cached); images are resized, converted to grayscale/RGB, flattened into pixel vectors, and normalized to `[0, 1]` — trained through the same Dense `MLP` (no convolutional layers). Binary/Multiclass Classification only.
- **Metrics**: R² (regression); accuracy, precision, recall, F1, confusion matrix (classification).
- **Plots**: loss curve every run, plus a predicted-vs-actual scatter (regression) or confusion matrix heatmap (classification), shown inline and saved to `plots/output/`.
- **Prediction UI**: after training, the Prediction tab rebuilds itself to match what was trained on — a number/dropdown input per feature column for tabular models, or a single image upload for image-folder models.

## Project Structure

```
app.py                  Gradio web app (training + prediction UI)
main.py                 Script entry point, trains a model from config.yaml
config.yaml             Dataset/model/training config for main.py
demo.mp4                Screen recording of the Gradio app (linked from Demo above)

core/
  network.py            MLP: builds layers, compiles, fit/predict/evaluate
  layer.py              Dense layer (forward/backward)
  neuron.py             Single-neuron reference implementation (unused by MLP)

activations/functions.py   linear, sigmoid, relu, tanh, softmax
losses/functions.py        MSE, binary cross-entropy, categorical cross-entropy
optimizers/optimizers.py   SGD, Adam, RMSprop
optimizers/scheduler.py    Constant, StepDecay, ExponentialDecay
regularization/            L1, L2, Dropout

utils/
  data.py               train_test_split, one_hot_encode, categorical encoders, BatchGenerator
  preprocessing.py       prepare_dataset() / prepare_image_dataset() / prepare_idx_dataset()
  dataset_loader.py      CSV loading
  image_dataset_loader.py  Image-folder loading, resize/flatten/normalize
  idx_dataset_loader.py    MNIST-style IDX dataset: download, cache, parse
  config_loader.py       YAML config loading
  metrics.py             accuracy, precision, recall, F1, confusion_matrix, r2_score
  init.py                Xavier / He weight initialization

plots/
  training_plots.py      Loss curve, regression scatter, confusion matrix heatmap
  output/                 Generated PNGs from the last training run

cache/
  idx_datasets/           Downloaded IDX dataset files (gitignore-worthy)
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
```

## Usage

### Gradio app (recommended)

```bash
uv run python app.py [--host HOST] [--port PORT] [--share] [--log-level LEVEL]
```

`--share` creates a public Gradio share link; `--log-level` (`DEBUG`/`INFO`/`WARNING`/`ERROR`, default `INFO`) controls console verbosity — training progress (epoch/loss, evaluation metrics) is logged via Python's `logging` module rather than `print`. Run with `--help` for the full list.

Opens a local web UI with two tabs:

- **Training** — pick a Dataset Type:
  - **Tabular (CSV)** — upload a CSV and set the target column. Class labels for classification tasks are auto-detected from the target column's unique values.
  - **Image Folder** — give the path to a local folder laid out as `root/<class_name>/*.png` (one subfolder per class), plus an image width/height and Grayscale/RGB color mode.
  - **IDX URL (e.g. MNIST)** — give 4 URLs (train images, train labels, test images, test labels) pointing at gzip-compressed IDX ubyte files; they're downloaded once and cached under `cache/idx_datasets/` (defaults to the real MNIST URLs). The provided test split is evaluated as-is; an eval split is carved out of the train portion.

  Regression isn't supported for either image mode. Pick a Task (Regression / Binary Classification / Multiclass Classification), configure the model architecture, optimizer, scheduler, regularization, and dropout, and train. Training history, evaluation metrics, and plots are shown after each run.
- **Prediction** — once a model is trained, this tab regenerates itself to match: a number/dropdown input per feature column for a tabular model, or a single image upload for an image-folder/IDX-trained model.

### Script (config-driven)

```bash
uv run python main.py [-c CONFIG] [--epochs N] [--batch-size N] [--learning-rate LR] [--log-level LEVEL]
```

`-c/--config` points at a YAML config file (default `config.yaml`); `--epochs`/`--batch-size`/`--learning-rate` override the corresponding config values for quick one-off experiments without editing the file; `--log-level` controls verbosity. Run with `--help` for the full list. A bad config path/key/value is reported as a clean one-line error (exit code 1), not a raw traceback.

Trains a single model as defined in `config.yaml`. `main.py` and `app.py` share the exact same preprocessing (`utils/preprocessing.py`), so `config.yaml` supports all three dataset types and tasks, same as the Gradio app. Pick the mode with `dataset.type`:

```yaml
dataset:
  # "tabular" (CSV, default) | "image_folder" | "idx_url"
  type: "tabular"

  url: "cleaned_insurance.csv"
  target: "charges"

  # "Regression" | "Binary Classification" | "Multiclass Classification"
  # (image_folder / idx_url only support the latter two)
  task: "Regression"

  test_size: 0.2
  eval_size: 0.1
  random_state: 42

  # --- type: "image_folder" ---
  # image_folder_path: "cleaned_datasets/images"   # one subfolder per class
  # image_size: [32, 32]                           # [width, height]
  # color_mode: "L"                                # "L" (grayscale) | "RGB"

  # --- type: "idx_url" ---
  # MNIST-style gzip-compressed IDX ubyte files, one URL each
  # (downloads are cached under cache/idx_datasets/). eval_size
  # carves an eval split out of the train portion; the test
  # portion is used as-is (not re-split).
  # train_images_url: "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz"
  # train_labels_url: "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz"
  # test_images_url: "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz"
  # test_labels_url: "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz"

model:
  layers: [5, 8, 16, 1]
  hidden_activation: "relu"
  # output_activation and the loss are derived from `dataset.task`
  dropout_rate: 0.0
  # "auto" (He for ReLU hidden layers, Xavier otherwise) | "xavier" | "he"
  weight_init: "auto"

training:
  epochs: 500
  batch_size: 32

optimizer:
  name: "adam"
  learning_rate: 0.01

scheduler:
  name: "step"       # "constant" | "step" | "exponential"
  step_size: 50       # used by "step"
  drop_rate: 0.5       # used by "step"
  decay_rate: 0.99      # used by "exponential"

regularization:
  name: "l2"          # "l1" | "l2"
  lambda: 0.01
```

As with the Gradio app, the last entry in `model.layers` must match the task: `1` for Regression/Binary Classification, or the number of classes detected in the target column for Multiclass Classification.

## Notes / Limitations

- Feature columns support both numeric and categorical (one-hot encoded) data; categorical columns with more than 50 unique values are rejected as likely identifiers rather than categories.
- The last layer size must match the task: `1` for regression/binary classification, or the number of detected classes for multiclass classification.
- Image datasets are trained as flattened pixel vectors through the same fully-connected `MLP` — there are no convolutional/pooling layers, so accuracy on real-world image datasets will be well below a CNN. This is meant as a baseline, not a competitive image classifier.
