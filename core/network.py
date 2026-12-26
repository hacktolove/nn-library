import logging

from core.layer import Dense
from losses.functions import Loss
from regularization.dropout import Dropout
from utils.data import BatchGenerator
from utils.metrics import (
    accuracy,
    precision,
    recall,
    f1_score,
    confusion_matrix,
    r2_score
)
import numpy as np
from optimizers.scheduler import ExponentialDecay

logger = logging.getLogger(__name__)

class MLP:
    """Multi-Layer Perceptron"""
    
    VALID_WEIGHT_INITS = ('auto', 'xavier', 'he')

    def __init__(self , layers_design ,inputs_count ,
                 hidden_activation='relu', output_activation='linear',
                 dropout_rate=0.0, weight_init='auto'):

        if weight_init not in self.VALID_WEIGHT_INITS:
            raise ValueError(
                f"Unsupported weight_init: {weight_init!r}. "
                f"Expected one of {self.VALID_WEIGHT_INITS}."
            )

        self.layer_sizes =layers_design
        self.layers = []
        inputs_width = inputs_count

        self.output_activation = output_activation

        for i,size in enumerate(self.layer_sizes):

            is_output_layer = i == len(self.layer_sizes) - 1

            activation = output_activation if is_output_layer  else hidden_activation

            if weight_init == 'auto':
                layer_weight_init = 'he' if activation == 'relu' else 'xavier'
            else:
                layer_weight_init = weight_init

            self.layers.append(Dense(inputs_width , size ,activation , layer_weight_init ))

            if is_output_layer == False and dropout_rate > 0.0:
                self.layers.append(Dropout(dropout_rate))


            inputs_width = size

    def compile(self, loss,scheduler, optimizer=None, regularization=None):
        self.loss = Loss(loss)
        self.optimizer = optimizer
        self.regularization = regularization

        self.scheduler = scheduler
    
    def fit(self, X_train, y_train, epochs,batch_size=32,
            validation_data=None, verbose=1):

            history = {
                "loss": [],
                "learning_rate": []
            }

            for epoch in range(epochs):

                generator = BatchGenerator(
                    X_train,
                    y_train,
                    batch_size=batch_size,
                    shuffle=True
                )

                learning_rate = self.scheduler.get_learning_rate(epoch)



                epoch_loss = 0.0

                for X_batch , Y_batch in generator:

                    output = X_batch

                    for i , layer in enumerate(self.layers):
                        output = layer.forward(output , True)


                    loss = self.loss.forward(output , Y_batch)

                    if self.regularization is not None:

                        for layer in self.layers:
                            if hasattr(layer, "W"):
                                loss += self.regularization.forward(layer.W)

                    epoch_loss += loss

                    dl_dy = self.loss.backward(output , Y_batch)


                    for layer in reversed(self.layers):
                        dl_dy = layer.backward(dl_dy)


                    # get each layer : w and b
                    params = self.get_params()

                    # get each layer : dw and db
                    grads = self.get_grads()

                    # update weights and biases for each layer
                    self.optimizer.update(params, grads , learning_rate)

                epoch_loss /= len(generator)

                history["loss"].append(epoch_loss)
                history["learning_rate"].append(learning_rate)

                logger.info(
                    "Epoch %d | LR: %.6f | Loss: %.4f",
                    epoch, learning_rate, epoch_loss
                )

            return history



    
    def predict(self, X):
        for layer in self.layers:
            X = layer.forward(X, False)
        return X
    
    def evaluate(self, X, y):
        y_pred = self.predict(X)

        loss =  self.loss.forward(y_pred , y)

        return self.get_metrics(loss , y , y_pred , self.output_activation)

    def get_params(self):
        params = []

        for layer in self.layers:
            if hasattr(layer, "W"):
                params.extend([
                    layer.W,
                    layer.b
                ])

        return params

    def get_grads(self):
        grads = []

        for layer in self.layers:
            if hasattr(layer, "W"):

                dW = layer.dL_dw

                if self.regularization is not None:
                    dW = dW + self.regularization.backward(layer.W)

                grads.extend([
                    dW,
                    layer.dL_db
                ])

        return grads

    def get_metrics(self,loss , y , y_pred , output_activation):
        # -------------------------
        # Regression
        # -------------------------

        if output_activation == "linear":

            r2 = r2_score(y, y_pred)

            logger.info("Loss: %.4f", loss)
            logger.info("R2:   %.4f", r2)

            return {
                "loss": loss,
                "r2": r2
            }

        # -------------------------
        # Binary classification
        # -------------------------

        elif output_activation == "sigmoid":

            y_pred_classes = (
                y_pred >= 0.5
            ).astype(int)

            y_true = np.asarray(y).reshape(-1)
            y_pred_classes = y_pred_classes.reshape(-1)

            acc = accuracy(
                y_true,
                y_pred_classes
            )

            prec = precision(
                y_true,
                y_pred_classes,
                average="binary"
            )

            rec = recall(
                y_true,
                y_pred_classes,
                average="binary"
            )

            f1 = f1_score(
                y_true,
                y_pred_classes,
                average="binary"
            )

            cm = confusion_matrix(
                y_true,
                y_pred_classes
            )

            logger.info("Accuracy:  %.4f", acc)
            logger.info("Precision: %.4f", prec)
            logger.info("Recall:    %.4f", rec)
            logger.info("F1 Score:  %.4f", f1)
            logger.info("Confusion Matrix:\n%s", cm)

            return {
                "loss": loss,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "confusion_matrix": cm
            }

        # -------------------------
        # Multi-class classification
        # -------------------------

        elif output_activation == "softmax":

            y_pred_classes = np.argmax(
                y_pred,
                axis=1
            )

            # Handle one-hot encoded y_true
            if y.ndim > 1 and y.shape[1] > 1:
                y_true = np.argmax(y, axis=1)
            else:
                y_true = np.asarray(y).reshape(-1)

            acc = accuracy(
                y_true,
                y_pred_classes
            )

            prec = precision(
                y_true,
                y_pred_classes,
                average="macro"
            )

            rec = recall(
                y_true,
                y_pred_classes,
                average="macro"
            )

            f1 = f1_score(
                y_true,
                y_pred_classes,
                average="macro"
            )

            cm = confusion_matrix(
                y_true,
                y_pred_classes
            )

            logger.info("Accuracy:  %.4f", acc)
            logger.info("Precision: %.4f", prec)
            logger.info("Recall:    %.4f", rec)
            logger.info("F1 Score:  %.4f", f1)
            logger.info("Confusion Matrix:\n%s", cm)

            return {
                "loss": loss,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "confusion_matrix": cm
            }



