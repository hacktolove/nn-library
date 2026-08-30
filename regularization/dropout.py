import numpy as np
class Dropout:
    def __init__(self, rate=0.5):
        self.rate = rate
        self.mask = None
    
    def forward(self, X, training=True):

        if not training:
            return X

        self.mask = (
            np.random.rand(*X.shape) >= self.rate
        ).astype(float)

        return X * self.mask / (1 - self.rate)
    
    def backward(self, dout):
        return dout * self.mask / (1 - self.rate)

