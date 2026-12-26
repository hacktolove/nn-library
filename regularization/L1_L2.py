import numpy as np


class Regularization:
    """Base class for weight regularizers"""

    def __init__(self, lambda_=0.01):
        self.lambda_ = lambda_

    def forward(self, weights):
        """Penalty added to the loss for reporting"""
        raise NotImplementedError

    def backward(self, weights):
        """Gradient added to dL_dw before the weight update"""
        raise NotImplementedError


class L1(Regularization):
    def forward(self, weights):
        return self.lambda_ * np.sum(np.abs(weights))

    def backward(self, weights):
        return self.lambda_ * np.sign(weights)


class L2(Regularization):
    def forward(self, weights):
        return self.lambda_ * np.sum(weights ** 2)

    def backward(self, weights):
        return 2 * self.lambda_ * weights
