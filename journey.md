# Neural Network From Scratch — Project Journey

This document tracks the evolution of the neural-network library we built from scratch using Python and NumPy.

## 1. Project foundation
Started building a neural-network library from scratch instead of relying on frameworks such as TensorFlow or PyTorch.

## 2. Basic project structure
Separated the project into modules such as:
- `network.py`
- `layer.py`
- `neuron.py`
- `activations.py`
- `losses.py`
- configuration files

## 3. Dense layer
Implemented a fully connected (`Dense`) layer with:
- weights
- biases
- forward propagation
- backward propagation

## 4. Forward propagation
Implemented:

`Z = X @ W + b`

followed by an activation function.

## 5. Backpropagation
Implemented the chain rule through the network so gradients can propagate from the output layer back toward the input.

## 6. Activation abstraction
Created an `Activation` class that selects the requested activation implementation.

Supported activations included:
- Linear
- ReLU
- Sigmoid
- Tanh

## 7. Linear activation
Implemented linear activation for regression:

`f(x) = x`

and its derivative.

## 8. ReLU activation
Implemented ReLU for hidden layers:

`f(x) = max(0, x)`

## 9. Sigmoid activation
Implemented sigmoid for binary classification.

## 10. Tanh activation
Implemented tanh as another hidden-layer activation.

## 11. Loss abstraction
Created a loss-function abstraction so the network can work with different objectives.

## 12. Mean Squared Error
Implemented MSE for regression:

`MSE = mean((y_pred - y_true)^2)`

## 13. Shape/broadcasting debugging
Found a major issue caused by:

- `y_pred` having shape `(1070, 1)`
- `y_true` having shape `(1070,)`

NumPy broadcasting produced `(1070, 1070)` instead of `(1070, 1)`.

Fixed the target shape by using:

`y.reshape(-1, 1)`

## 14. Backward-pass debugging
Fixed matrix-shape problems in the Dense layer's backward pass.

The main gradient flow became:

`dL/dy → dL/dz → dL/dW, dL/db → dL/dX`

## 15. Data splitting
Added train/test splitting.

The dataset was further divided into:
- training set
- evaluation/validation set
- test set

## 16. Feature scaling
Applied `StandardScaler` to the input features.

This dramatically improved numerical stability compared with training directly on the original insurance values.

## 17. Target scaling
For regression, also scaled the target values.

This brought the initial MSE into a much more manageable range.

## 18. Initialization problem
Observed unstable training with poor initialization and an excessively large loss.

The model eventually produced exploding values and `NaN`.

## 19. Why initialization matters
Learned that weight initialization affects how signals and gradients propagate through deep networks.

Poor initialization can contribute to:
- vanishing gradients
- exploding gradients
- unstable training

## 20. Xavier initialization
Implemented Xavier initialization for layers where it is appropriate, especially linear-output layers.

## 21. He initialization
Implemented He initialization for ReLU layers.

The network now selects initialization based on the activation.

## 22. Improved training
After scaling and using better initialization, training became much more stable.

The regression loss decreased steadily instead of exploding.

## 23. Longer training
Increased training from around 100 epochs to 500 epochs.

The model reached a training loss of approximately `0.23`.

## 24. Evaluation
Added a separate evaluation set.

One experiment produced an evaluation loss of approximately:

`0.1893`

## 25. Regression metrics
Added regression evaluation using R².

One experiment achieved approximately:

`R² = 0.853`

## 26. Classification metrics
Added support for metrics such as:
- accuracy
- precision
- recall
- F1 score
- confusion matrix

## 27. Metric selection
Made evaluation depend on the output activation:
- `linear` → regression metrics
- `sigmoid` → binary-classification metrics
- `softmax` → multi-class metrics

## 28. Softmax and classification loss
Reviewed why softmax is commonly coupled with cross-entropy.

The design was changed so softmax is handled together with the classification loss rather than treating it as an ordinary independent activation.

## 29. L1 regularization
Implemented the L1 regularization interface.

L1 penalizes the absolute values of weights and can encourage sparse models.

## 30. L2 regularization
Implemented L2 regularization.

L2 penalizes large weights and helps control model complexity.

## 31. Regularization experiments
Compared regularized and non-regularized models.

The experiments showed that L2 regularization improved evaluation performance in the insurance regression task.

## 32. Lambda experiments
Learned that the regularization strength (`lambda`) must be chosen carefully.

A value that is too large can over-penalize the model and cause underfitting.

## 33. Dropout
Implemented a Dropout layer with:
- dropout rate
- random mask
- training mode
- inference mode
- backward propagation

## 34. Dropout behavior
Learned that dropout should only randomly deactivate units during training.

During prediction/evaluation, dropout must be disabled.

## 35. Dropout experiment
Adding dropout increased the loss substantially in the current insurance experiment.

This demonstrated that regularization methods do not automatically improve every dataset/model configuration.

## 36. Comparing regularization methods
Experimentally compared L2 with dropout.

The current experiments showed that:

`L2 + no dropout`

produced the lowest evaluation loss, around `0.18`.

## 37. Optimizer abstraction
Created an optimizer abstraction so parameter updates are separated from the neural-network layers.

Implemented:
- SGD
- Adam
- RMSprop

## 38. Learning-rate scheduling
Added learning-rate schedulers:
- Constant
- StepDecay
- ExponentialDecay

The optimizer receives the current learning rate for each update, allowing the learning rate to change during training.

## 41. Configurable training pipeline
Moved dataset/training configuration toward YAML/config-driven execution.

The dataset can be specified using a CSV path or URL, together with the target column, instead of hard-coding the dataset inside the training code.

---

## Current architecture

The project now contains the major building blocks of a small neural-network framework:

- Dense layers
- Activation functions
- Loss functions
- Backpropagation
- Weight initialization
- Data splitting
- Data normalization/scaling
- Mini-batch training
- L1 regularization
- L2 regularization
- Dropout
- SGD
- Adam
- RMSprop
- Learning-rate scheduling
- Regression metrics
- Classification metrics
- YAML-based configuration
- Dataset loading

## Current goal

Continue turning the project into a small, framework-like neural-network library that can train different datasets and support both:

- Regression
- Binary classification
- Multi-class classification

while keeping the implementation understandable and built primarily from scratch with NumPy.
