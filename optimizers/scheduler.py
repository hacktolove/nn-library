class Scheduler:
    """Base class for learning rate schedulers."""

    def __init__(self, learning_rate=0.001):
        self.learning_rate = learning_rate

    def get_learning_rate(self, epoch):
        raise NotImplementedError


class Constant(Scheduler):
    """
    Keeps the learning rate constant.

    Example:
        learning_rate = 0.001

        Epoch 0 -> 0.001
        Epoch 1 -> 0.001
        Epoch 2 -> 0.001
        ...
    """

    def get_learning_rate(self, epoch):
        return self.learning_rate


class StepDecay(Scheduler):
    """
    Reduces the learning rate by a factor every `step_size` epochs.

    Example:
        learning_rate = 0.01
        drop_rate = 0.5
        step_size = 10

        Epoch 0  -> 0.01
        Epoch 9  -> 0.01
        Epoch 10 -> 0.005
        Epoch 19 -> 0.005
        Epoch 20 -> 0.0025
    """

    def __init__(
        self,
        learning_rate=0.001,
        drop_rate=0.5,
        step_size=10
    ):
        super().__init__(learning_rate)

        self.drop_rate = drop_rate
        self.step_size = step_size

    def get_learning_rate(self, epoch):

        decay_steps = epoch // self.step_size

        return self.learning_rate * (
            self.drop_rate ** decay_steps
        )


class ExponentialDecay(Scheduler):
    """
    Continuously decreases the learning rate exponentially.

    Formula:

        lr = initial_lr * decay_rate^epoch

    Example:
        learning_rate = 0.01
        decay_rate = 0.95

        Epoch 0 -> 0.010000
        Epoch 1 -> 0.009500
        Epoch 2 -> 0.009025
        ...
    """

    def __init__(
        self,
        learning_rate=0.001,
        decay_rate=0.95
    ):
        super().__init__(learning_rate)

        self.decay_rate = decay_rate

    def get_learning_rate(self, epoch):

        return self.learning_rate * (
            self.decay_rate ** epoch
        )
