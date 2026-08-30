import numpy as np
class Activation:
    def __init__(self , activation_type='sigmoid'):
        if activation_type == 'linear':
            self.activation_class = Linear(self)

        if activation_type== 'sigmoid':
            self.activation_class = Sigmoid(self)

        if activation_type== 'relu':
            self.activation_class = ReLU(self)

        if activation_type== 'tanh':
            self.activation_class = Tanh(self)
        
        if activation_type == 'softmax':
            self.activation_class = Softmax(self)

    def forward(self, Z): 
        return self.activation_class.forward(Z)

    def backward(self, Z):
        return self.activation_class.backward(Z)


class Linear(Activation):
    def forward(self, Z):
        return Z
    def backward(self, Z):
        return np.ones_like(Z)

class Sigmoid(Activation):
    def forward(self, Z):
        return 1/(1+np.exp(-Z))
    def backward(self, Z):
        return (1/(1+np.exp(-Z))) * (1-1/(1+np.exp(-Z)))

class ReLU(Activation):
    def forward(self, Z): 
        return np.maximum(0,Z)
    def backward(self, Z):
        return (Z>0).astype(float)


class Tanh(Activation):
    def forward(self, Z):
        return np.tanh(Z)
    def backward(self, Z):
        return 1-np.tanh(Z)**2

class Softmax(Activation):
    def forward(self, Z):
        shifted = Z - np.max(Z, axis=-1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    def backward(self, Z):
        # Paired with CrossEntropy, which returns the fused
        # (y_pred - y_true) gradient directly, so the activation's
        # own backward is a pass-through (see Linear/MSE for the
        # same pattern).
        return np.ones_like(Z)