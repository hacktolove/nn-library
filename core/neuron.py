import numpy as np
from activations.functions import Activation

class Neuron:
    """Single neuron with configurable activation function"""
    
    def __init__(self, n_inputs, activation='linear'):
        """
        Initialize neuron with random weights
        
        Args:
            n_inputs: Number of input features
            activation: Activation function name
        """
        # TODO: Initialize weights and bias
        self.w = np.random.randn(n_inputs) * 0.01
        self.b = np.array([0.0])


        self.activate = Activation(activation_type=activation)
    
    def forward(self, x):
        """Forward pass"""

        self.x = x

        self.z = x @ self.w + self.b


        # Activate

        self.y_pred = self.activate.forward(self.z)

        return self.y_pred

    def backward(self, dL_dy):
        """Backward pass"""

        dy_dz = self.activate.backward(self.z)


        dL_dz = dL_dy * dy_dz

        dL_dw =  self.x.T @ dL_dz 

        dL_db = dL_dz

        dL_db = dL_dz.sum(axis=0, keepdims=True)
        dL_dx = np.outer(dL_dz, self.w)


        self.dL_dw = dL_dw
        self.dL_db = dL_db


        return dL_dx

    def update_parameters(self, learning_rate):
        self.w -= learning_rate * self.dL_dw
        self.b -= learning_rate * self.dL_db