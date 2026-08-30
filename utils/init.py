import numpy as np

def zeros(shape):
    return np.zeros(shape)

def ones(shape):
    return np.ones(shape)

def random(shape, mean=0.0, std=0.01):
    return np.random.randn(*shape) * scale

def xavier(shape):

    n_in, n_out = shape[0], shape[1]
    scale = np.sqrt(2.0 / (n_in + n_out))
    return np.random.randn(*shape) * scale

def he(shape):

    n_in = shape[0]
    scale = np.sqrt(2.0 / n_in)
    return np.random.randn(*shape) * scale