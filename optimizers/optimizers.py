import numpy as np


class Optimizer:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update(self, params, grads, learning_rate=None):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent"""

    def update(self, params, grads, learning_rate=None):

        lr = learning_rate if learning_rate is not None else self.learning_rate

        for param, grad in zip(params, grads):
            param -= lr * grad


class Adam(Optimizer):
    """Adam optimizer"""

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        super().__init__(learning_rate)

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m = None
        self.v = None
        self.t = 0

    def update(self, params, grads, learning_rate=None):

        lr = learning_rate if learning_rate is not None else self.learning_rate

        if self.m is None:
            self.m = [
                np.zeros_like(param)
                for param in params
            ]

            self.v = [
                np.zeros_like(param)
                for param in params
            ]

        self.t += 1

        for i, (param, grad) in enumerate(zip(params, grads)):

            # First moment
            self.m[i] = (
                self.beta1 * self.m[i]
                + (1 - self.beta1) * grad
            )

            # Second moment
            self.v[i] = (
                self.beta2 * self.v[i]
                + (1 - self.beta2) * grad ** 2
            )

            # Bias correction
            m_hat = self.m[i] / (
                1 - self.beta1 ** self.t
            )

            v_hat = self.v[i] / (
                1 - self.beta2 ** self.t
            )

            # Update
            param -= (
                lr
                * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )


class RMSprop(Optimizer):
    """RMSprop optimizer"""

    def __init__(
        self,
        learning_rate=0.001,
        decay=0.9,
        epsilon=1e-8
    ):
        super().__init__(learning_rate)

        self.decay = decay
        self.epsilon = epsilon

        self.cache = None

    def update(self, params, grads, learning_rate=None):

        lr = learning_rate if learning_rate is not None else self.learning_rate

        if self.cache is None:
            self.cache = [
                np.zeros_like(param)
                for param in params
            ]

        for i, (param, grad) in enumerate(zip(params, grads)):

            # Moving average of squared gradients
            self.cache[i] = (
                self.decay * self.cache[i]
                + (1 - self.decay) * grad ** 2
            )

            # Update
            param -= (
                lr
                * grad
                / (
                    np.sqrt(self.cache[i])
                    + self.epsilon
                )
            )