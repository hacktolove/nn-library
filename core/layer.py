import numpy as np
from activations.functions import Activation 
from utils.init import he,xavier,zeros

class Dense:
    """Fully connected layer"""
    
    def __init__(self, n_inputs, n_neurons, activation='relu', 
                 weight_init='xavier'):


                if(weight_init == 'xavier'):
                    self.W = xavier((n_inputs , n_neurons))
                if(weight_init == 'he'):
                    self.W = he((n_inputs , n_neurons))


                self.b = zeros((1, n_neurons))

                self.activate = Activation(activation_type=activation)

    
    def forward(self, X, training=True):

        self.X = X

        self.z = X @ self.W + self.b

        self.y_pred = self.activate.forward(self.z)

        return self.y_pred

    
    def backward(self, dL_dy):

        dy_dz = self.activate.backward(self.z)

        dL_dz = dL_dy * dy_dz


        self.dL_dw = self.X.T @ dL_dz

        self.dL_db = np.sum(dL_dz, axis=0 , keepdims=True)


        dL_dx = dL_dz @ self.W.T


        return dL_dx
    
    def get_gradients(self):
        # TODO
        pass
