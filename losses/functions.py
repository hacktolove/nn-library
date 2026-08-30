import numpy as np
class Loss:
    def __init__(self , loss_function):

        if loss_function == 'mse':
            self.activation_class =  MSE(self)
        
        if loss_function == 'binary_classification':
            self.activation_class =  BinaryCrossEntropy(self)

        if loss_function == 'multi_class_classification':
            self.activation_class =  CrossEntropy(self)

        # finish rest
    def forward(self, y_pred, y_true):
        return self.activation_class.forward(y_pred,y_true)
    def backward(self , y_pred , y_true):
        return self.activation_class.backward(y_pred , y_true)


class MSE(Loss):
    def forward(self, y_pred, y_true):
        self.y_pred = y_pred
        self.y_true = y_true

        return np.mean((y_pred - y_true)**2)

    def backward(self, y_pred, y_true): 
        return 2 * (y_pred - y_true) / y_true.size


class BinaryCrossEntropy(Loss):
    def forward(self, y_pred, y_true):
        # Avoid log(0)
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)

        # y_true is a single 0/1 column (sigmoid output has 1 unit)
        loss = -(
            y_true * np.log(y_pred) +
            (1 - y_true) * np.log(1 - y_pred)
        )

        return np.mean(loss)

    def backward(self, y_pred, y_true):
        n = y_true.shape[0]
        eps = 1e-15

        y_pred = np.clip(y_pred, eps, 1 - eps)

        # dL / dy_pred
        return (y_pred - y_true) / (y_pred * (1 - y_pred) * n)


class CrossEntropy(Loss):

    def forward(self, y_pred, y_true):
        # y_pred is already softmax probabilities (the output
        # layer's Softmax activation runs before the loss sees it)
        eps = 1e-15

        loss = -np.sum(
            y_true * np.log(y_pred + eps),
            axis=1
        )

        return np.mean(loss)

    def backward(self, y_pred, y_true):
        n = y_true.shape[0]

        # Fused softmax + cross-entropy gradient; Softmax.backward
        # is a pass-through so this reaches the layer unchanged.
        return (y_pred - y_true) / n