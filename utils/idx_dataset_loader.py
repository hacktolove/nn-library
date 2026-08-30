import gzip
import os
import struct
import urllib.request

import numpy as np

CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cache",
    "idx_datasets"
)

IDX_IMAGES_MAGIC = 2051
IDX_LABELS_MAGIC = 2049


def _download(url, cache_dir):
    """
    Download `url` into `cache_dir`, reusing an existing local
    copy if one is already there. Returns the local file path.
    """

    os.makedirs(cache_dir, exist_ok=True)

    filename = os.path.basename(url.split("?")[0])
    local_path = os.path.join(cache_dir, filename)

    if not os.path.exists(local_path):

        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        except Exception as error:
            raise ValueError(
                f"Failed to download '{url}': {error}"
            )

        with open(local_path, "wb") as f:
            f.write(data)

    return local_path


def _read_gzip_bytes(path):

    with gzip.open(path, "rb") as f:
        return f.read()


def _parse_idx_images(data):
    """
    Parse an IDX3 (images) byte buffer into a flattened float32
    array of shape (n_images, rows * cols) with pixel values in
    [0, 255], plus the (width, height) of each image.
    """

    magic, n_images, rows, cols = struct.unpack(">IIII", data[:16])

    if magic != IDX_IMAGES_MAGIC:
        raise ValueError(
            f"Not an IDX3 image file (magic number {magic}, "
            f"expected {IDX_IMAGES_MAGIC})."
        )

    pixels = np.frombuffer(data[16:], dtype=np.uint8)

    expected = n_images * rows * cols

    if pixels.size != expected:
        raise ValueError(
            f"IDX image file size mismatch: expected {expected} pixel "
            f"bytes, found {pixels.size}."
        )

    images = pixels.reshape(n_images, rows * cols).astype(np.float32)

    return images, (cols, rows)


def _parse_idx_labels(data):
    """
    Parse an IDX1 (labels) byte buffer into an array of labels.
    """

    magic, n_labels = struct.unpack(">II", data[:8])

    if magic != IDX_LABELS_MAGIC:
        raise ValueError(
            f"Not an IDX1 label file (magic number {magic}, "
            f"expected {IDX_LABELS_MAGIC})."
        )

    labels = np.frombuffer(data[8:], dtype=np.uint8)

    if labels.size != n_labels:
        raise ValueError(
            f"IDX label file size mismatch: expected {n_labels} labels, "
            f"found {labels.size}."
        )

    return labels


def load_idx_dataset(
    train_images_url, train_labels_url,
    test_images_url, test_labels_url,
    cache_dir=CACHE_DIR
):
    """
    Download (and cache) an MNIST-style IDX dataset from 4 URLs
    pointing at gzip-compressed ubyte files, and parse it into
    flattened pixel arrays + integer labels.

    Returns (X_train, y_train, X_test, y_test, image_size,
    color_mode). image_size is (width, height); color_mode is
    always "L" since IDX images are single-channel.
    """

    train_images_path = _download(train_images_url, cache_dir)
    train_labels_path = _download(train_labels_url, cache_dir)
    test_images_path = _download(test_images_url, cache_dir)
    test_labels_path = _download(test_labels_url, cache_dir)

    X_train, train_image_size = _parse_idx_images(
        _read_gzip_bytes(train_images_path)
    )
    y_train = _parse_idx_labels(_read_gzip_bytes(train_labels_path))

    X_test, test_image_size = _parse_idx_images(
        _read_gzip_bytes(test_images_path)
    )
    y_test = _parse_idx_labels(_read_gzip_bytes(test_labels_path))

    if train_image_size != test_image_size:
        raise ValueError(
            f"Train images are {train_image_size} but test images are "
            f"{test_image_size} — they must match."
        )

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"Train images ({X_train.shape[0]}) and train labels "
            f"({y_train.shape[0]}) counts don't match."
        )

    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            f"Test images ({X_test.shape[0]}) and test labels "
            f"({y_test.shape[0]}) counts don't match."
        )

    return X_train, y_train, X_test, y_test, train_image_size, "L"
