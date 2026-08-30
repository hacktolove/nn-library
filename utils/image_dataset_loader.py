import os

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif")

COLOR_MODES = {
    "Grayscale": "L",
    "RGB": "RGB"
}


def load_image_folder(root_dir, image_size=(32, 32), color_mode="L"):
    """
    Load an image classification dataset laid out as:

        root_dir/
            class_a/
                img1.png
                img2.png
            class_b/
                img3.jpg
                ...

    Each subdirectory name is treated as the class label. Images
    are resized to `image_size` (width, height), converted to
    `color_mode` ("L" for grayscale, "RGB" for color), and
    flattened into a 1D pixel vector.

    Returns (X, y): X is a float32 array of shape
    (n_samples, width * height * channels) with raw pixel values
    in [0, 255]; y is an array of string class labels (the
    subdirectory names).
    """

    if not root_dir or not os.path.isdir(root_dir):
        raise ValueError(
            f"Image folder not found: '{root_dir}'"
        )

    class_names = sorted(
        name for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    )

    if len(class_names) < 2:
        raise ValueError(
            f"Expected at least 2 class subfolders under "
            f"'{root_dir}' (one per class), found {len(class_names)}: "
            f"{class_names}"
        )

    images = []
    labels = []

    for class_name in class_names:

        class_dir = os.path.join(root_dir, class_name)

        for filename in sorted(os.listdir(class_dir)):

            if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
                continue

            path = os.path.join(class_dir, filename)

            with Image.open(path) as img:
                img = img.convert(color_mode)
                img = img.resize(image_size)
                pixels = np.asarray(img, dtype=np.float32)

            images.append(pixels.reshape(-1))
            labels.append(class_name)

    if len(images) == 0:
        raise ValueError(
            f"No supported image files found under '{root_dir}'. "
            f"Supported extensions: {SUPPORTED_EXTENSIONS}"
        )

    X = np.stack(images)
    y = np.array(labels)

    return X, y


def preprocess_single_image(image, image_size=(32, 32), color_mode="L"):
    """
    Resize/convert/flatten/normalize a single PIL image the same
    way load_image_folder() does, for prediction on new images.

    Returns a float32 array of shape (1, width * height * channels)
    with pixel values in [0, 1].
    """

    img = image.convert(color_mode)
    img = img.resize(image_size)

    pixels = np.asarray(img, dtype=np.float32).reshape(1, -1)

    return pixels / 255.0
