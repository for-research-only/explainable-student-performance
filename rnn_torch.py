import functools
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import sklearn.metrics
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import expit
from packaging import version
import dill
import sklearn
from experiment import Experiment
from hyperparameters import SWEEP_CONFIG, TRAINING_CONFIG
from rnncell import CustomRNNCell
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from config import GLOBAL_RANDOM_SEED, TRIVIAL_NUMBER

import argparse


class RNN(nn.Module):
    def __init__(
            self, input_shape, layer_configs, optimizer_name='adam', optimizer_params=None,
            regression=False
    ):
        """
        Initialize the RNN model.

        :param input_shape: Shape of the input data (timesteps, features).
        :param layer_configs: Configuration for the RNN layers.
        :param optimizer_name: Name of the optimizer to use.
        :param optimizer_params: Parameters for the optimizer.
        :param regression: Whether the model is for regression or classification.
        """
        super(RNN, self).__init__()

        self.config = layer_configs
        config = self.config
        timesteps, features = input_shape
        # If the model is for regression, the output layer should not have a sigmoid activation.
        self._regression = regression
        print(f"Regression: {self._regression}")
        print("If the model is for regression, the output is non-negative.")
        self.l1_factor = 0
        self.l2_factor = 0
        if not regression:
            self._default_pred_threshold = 0.5  # Default threshold for binary classification

        self.layers = nn.ModuleList()
        self.batch_norm_layers = nn.ModuleList() if config.get(
            'batch_norm', False) else None
        if 'dropout_rate' in config and config['dropout_rate'] is not None and \
                config['dropout_rate'] > 0:
            self.dropout = config['dropout_rate']

        self.rnn_activations = config.get('rnn_activations', 'relu')
        if isinstance(self.rnn_activations, str):
            self.rnn_activations = [
                self.rnn_activations] * len(config['rnn_units'])

        if 'l1_reg' in config:
            self.l1_factor = config['l1_reg']
        if 'l2_reg' in config:
            self.l2_factor = config['l2_reg']

        prev_dim = features

        first_num_neurons = config['rnn_units'][0]
        tmp = [first_num_neurons - z for z in config['rnn_units']]
        assert sum(tmp) == 0, \
            "The first dense layer should have the same number of units as the last RNN layer."
        num_layers = len(config['rnn_units'])

        if config['rnn_type'].lower() == 'rnn':
            base = nn.RNN(
                input_size=prev_dim,
                hidden_size=first_num_neurons,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=config['bidirectional']
            )
        elif config['rnn_type'].lower() == 'gru' or config['rnn_type'].lower() == 'general_rnn':
            # General RNN is the same as GRU, it is one of the RNN types that the study is interested in.
            base = nn.GRU(
                input_size=prev_dim,
                hidden_size=first_num_neurons,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=config['bidirectional']
            )
        else:
            raise ValueError(
                "Unsupported RNN type: {}".format(config['rnn_type']))

        self.layers.append(base)
        prev_dim = first_num_neurons * \
            2 if config['bidirectional'] else first_num_neurons

        assert self.batch_norm_layers is None, "Batch normalization is not supported for RNN."

        # Activation functions
        self.activation_funcs = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'none': nn.Identity(),
            'elu': nn.ELU()
        }

        # Dense layers
        dense_activation = config.get('dense_activation', 'relu')
        dense_activation = self.activation_funcs[dense_activation]

        num_neurons_in_dense_layers = config.get('dense_units', [])
        if len(num_neurons_in_dense_layers) > 0 and num_neurons_in_dense_layers[0] > 0:
            for i, units in enumerate(num_neurons_in_dense_layers):
                self.layers.append(nn.Linear(prev_dim, units))
                self.layers.append(dense_activation)
                if self.batch_norm_layers is not None:
                    self.layers.append(nn.BatchNorm1d(units))
                if hasattr(self, 'dropout') and self.dropout is not None:
                    dropout_tmp = nn.Dropout(self.dropout)
                    self.layers.append(dropout_tmp)
                prev_dim = units

        # Output layer
        self.layers.append(nn.Linear(prev_dim, config['output_units']))

        # Optimizer
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(self.parameters(), **optimizer_params)
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(self.parameters(), **optimizer_params)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    def forward(self, x, length=None, start_index=0):
        """Forward pass through the model.

        :param x: Input data.
        :param length: Length of the input sequence.
        :param start_index: Start index for the input sequence.
        :return: Output of the model.
        """
        prediction, probabilities, logits = self.pred_prob_logits(
            x, length, start_index)
        return probabilities

    def pred_logits(self, x, length=None, start_index=0):
        """Forward pass through the model to get logits.

        :param x: Input data.
        :param length: Length of the input sequence.
        :param start_index: Start index for the input sequence.
        :return: Logits of the model.
        """
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)

        input_t = x.clone()
        if input_t.dim() == 2:
            input_t = input_t.unsqueeze(2)
        elif input_t.dim() == 1:
            input_t = input_t.unsqueeze(0).unsqueeze(2)
        input_t = input_t[:, start_index:, :]  # Adjust the start index
        if length is None:
            length = input_t.size(1)  # Assume all timesteps are valid

        for i, layer in enumerate(self.layers):
            if isinstance(layer, CustomRNNCell):
                input_t = layer(input_t, length)
            elif isinstance(layer, (nn.RNN, nn.GRU, nn.LSTM)):
                if length < input_t.size(1):
                    # Pack the padded input sequence
                    packed_input = pack_padded_sequence(
                        input_t, [length] * x.shape[0], batch_first=True,
                        enforce_sorted=False)
                    packed_output, hidden = layer(packed_input)
                    # Unpack the output with default padding (0)
                    output, output_lengths = pad_packed_sequence(
                        packed_output, batch_first=True)
                    input_t = output
                else:  # No need to pack the input sequence
                    input_t, hidden = layer(input_t)
            else:
                if input_t.dim() > 2:
                    # Obtain the last timestep output
                    input_t = input_t[:, -1, :]
                input_t = layer(input_t)

        logits = input_t
        return logits

    def get_l1_l2_loss(self):
        """
        Calculate L1 and L2 regularization loss according to the model's parameters.

        :return: L1 and L2 regularization loss."""
        l1_loss = 0
        l2_loss = 0

        if self.l1_factor > 0:
            l1_loss = sum(param.abs().sum()
                          for param in self.parameters())

        if self.l2_factor > 0:
            l2_loss = sum(param.pow(2).sum()
                          for param in self.parameters())

        return self.l1_factor * l1_loss + self.l2_factor * l2_loss

    def report(self, losses, batch_sizes, y, y_proba, epoch, time, training=True):
        """
        Report the training or validation results.

        :param losses: List of losses for the current epoch.
        :param batch_sizes: List of batch sizes for the current epoch.
        :param y: True labels.
        :param y_proba: Predicted probabilities.
        :param epoch: Current epoch number.
        :param time: Time taken for the current epoch.
        :param training: Whether the report is for training or validation.
        """
        template = "{} | epoch {:>2} | "

        loss = np.average(losses, weights=batch_sizes)
        if not self._regression:
            # Convert to binary predictions
            y_pred = np.where(expit(y_proba) >= 0.5, 1, 0)
            if y_pred.ndim > 2:
                # Obtain the last timestep output
                y_pred = y_pred[:, -1, :]
            elif y_pred.ndim == 2:
                y_pred = y_pred[:, -1]

            if y_pred.ndim == 1 and y.ndim == 2:
                y = y_pred[:, np.newaxis]

            acc = accuracy_score(y, y_pred)
            template += "acc: {:.4f} | loss: {:.4f} | time: {:.2f}"
            print(template.format(
                'train' if training else 'valid', epoch + 1, acc, loss, time))
        else:
            acc = "N/A"
            rmse = np.sqrt(loss)  # Root mean squared error
            template += "acc: {} | rmse: {:.4f} | time: {:.2f}"

            print(template.format(
                'train' if training else 'valid', epoch + 1, acc, rmse, time))

    def train_step(self, iterator, criterion, batch_size, optimizer,
                   length=None, device='cpu', time_start_index=0):
        """
        Perform a training step.

        :param iterator: DataLoader iterator for training data.
        :param criterion: Loss function.
        :param batch_size: Batch size for training. (Deprecated)
        :param optimizer: Optimizer for training.
        :param length: Length of the input sequence.
        :param device: Device to use for training (CPU or GPU).
        :param time_start_index: Start index for the input sequence.
        :return: Dictionary containing training results.
        """
        model = self
        model.train()
        y_preds = []
        losses = []
        batch_sizes = []
        tic = time.time()

        # Check if model parameters require gradients
        # for param in model.parameters():
        #     # Should print True
        #     print(f"Param requires_grad: {param.requires_grad}")

        # Batch size is determined when creating the DataLoader
        for Xi, yi in iterator:
            Xi, yi = Xi.to(device), yi.to(device)
            optimizer.zero_grad()
            # No need to use y_pred = self.predict(Xi) here
            # as we defined the loss function as BCEWithLogitsLoss
            # which combines a sigmoid activation function and the BCE loss
            y_pred = model(Xi, length, start_index=time_start_index)
            if y_pred.ndim == 3:
                assert y_pred.size(
                    2) == 1, "The output should have only one unit."
                y_pred = y_pred[:, :, 0]
                loss = criterion(y_pred, yi.unsqueeze(
                    1).repeat(1, y_pred.size(1)))
            else:
                loss = criterion(y_pred, yi.unsqueeze(
                    1) if y_pred.ndim == 2 and yi.ndim == 1 else yi)

            loss += self.get_l1_l2_loss()  # Add L1 and L2 regularization
            loss.backward()
            optimizer.step()
            y_preds.append(y_pred)
            losses.append(loss.item())
            batch_sizes.append(len(Xi))

        toc = time.time()
        return {
            'losses': losses,
            'batch_sizes': batch_sizes,
            'y_proba': torch.cat(y_preds).cpu().detach().numpy(),
            'time': toc - tic,
        }

    def valid_step(self, iterator, criterion, batch_size,
                   length=None, device='cpu', time_start_index=0):
        """
        Perform a validation step.

        :param iterator: DataLoader iterator for validation data.
        :param criterion: Loss function.
        :param batch_size: Batch size for validation. (Deprecated)
        :param length: Length of the input sequence.
        :param device: Device to use for validation (CPU or GPU).
        :param time_start_index: Start index for the input sequence.
        :return: Dictionary containing validation results.
        """
        model = self
        model.eval()
        y_preds = []
        losses = []
        batch_sizes = []
        tic = time.time()
        with torch.no_grad():
            for Xi, yi in iterator:
                Xi, yi = Xi.to(device), yi.to(device)
                y_pred = model(Xi, length, start_index=time_start_index)
                if y_pred.ndim == 3:
                    loss = criterion(
                        y_pred.squeeze(), yi.unsqueeze(1).repeat(1, 42))
                else:
                    if yi.ndim == 1 and y_pred.ndim == 2:
                        yi = yi.unsqueeze(1)
                    loss = criterion(y_pred, yi)
                y_preds.append(y_pred)
                loss = loss.item()
                losses.append(loss)
                batch_sizes.append(len(Xi))

        toc = time.time()
        return {
            'losses': losses,
            'batch_sizes': batch_sizes,
            'y_proba': torch.cat(y_preds).cpu().detach().numpy(),
            'time': toc - tic,
        }

    def pred_prob_logits(self, X, length=None, time_start_index=0, threshold=None):
        """
        Predict probabilities and logits for the input data.

        :param X: Input data.
        :param length: Length of the input sequence.
        :param time_start_index: Start index for the input sequence.
        :param threshold: Threshold for binary classification.
        :return: Tuple of predictions, probabilities, and logits.
        """
        if threshold is None:
            if hasattr(self, '_default_pred_threshold'):
                threshold = self._default_pred_threshold  # Use the default threshold
            else:
                threshold = 0.5

        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()

        # Convert input data to PyTorch tensor if it is not already
        if isinstance(X, np.ndarray):
            X_to_use = torch.tensor(X, dtype=torch.float32)
        else:
            X_to_use = X  # Assuming X is already a PyTorch tensor

        # Move to the same device as the model (CPU or GPU)
        X_to_use = X_to_use.to(self.device())

        # Ensure requires_grad is set to True if you need gradients
        # X_to_use.requires_grad = True

        # Forward pass through the model
        logits = self.pred_logits(X_to_use, length=length,
                                  start_index=time_start_index)

        if logits.dim() > 2:
            # Obtain the last timestep output
            logits = logits[:, -1, :]

        if not hasattr(self, '_regression') or not self._regression:
            # Apply sigmoid to get probabilities
            probabilities = torch.sigmoid(logits)
            # Convert probabilities to binary predictions (0 or 1)
            # or .long() if needed
            prediction = (probabilities >= threshold).float()
        else:
            probabilities = None
            # Apply ReLU to the logits since the model output is used to predict
            # assessment scores.
            prediction = torch.relu(logits)
        return prediction, probabilities, logits

    def predict_logits(self, X, length=None, time_start_index=0, threshold=None):
        """
        Predict logits for the input data.

        :param X: Input data.
        :param length: Length of the input sequence.
        :param time_start_index: Start index for the input sequence.
        :param threshold: Threshold for binary classification.
        :return: Logits of the model.
        """
        prediction, probabilities, logits = self.pred_prob_logits(
            X, length, time_start_index, threshold)
        if isinstance(logits, torch.Tensor):
            logits = logits.cpu().detach().numpy()
        return logits

    def predict_proba(self, X, length=None, time_start_index=0, threshold=None):
        """
        Predict probabilities for the input data.

        :param X: Input data.
        :param length: Length of the input sequence.
        :param time_start_index: Start index for the input sequence.
        :param threshold: Threshold for binary classification.
        :return: Probabilities of the model.
        """
        prediction, probabilities, logits = self.pred_prob_logits(
            X, length, time_start_index, threshold)
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().detach().numpy()
        return probabilities

    def predict(self, X, length=None, time_start_index=0, threshold=None):
        prediction, probabilities, logits = self.pred_prob_logits(
            X, length, time_start_index, threshold)
        return prediction

    def fit(
            self,
            X_train,
            y_train,
            validation_data=None,
            batch_size=32,
            epochs=200,
            lr=0.001,
            optimizer_name=None,
            optimizer_params=None,
            # length_for_pred=None,
            device='cpu',
            verbose=0,
            time_start_index=0,
            **kwargs
    ):
        """
        Train the model.

        :param X_train: Training data.
        :param y_train: Training labels.
        :param validation_data: Validation data and labels.
        :param batch_size: Batch size for training.
        :param epochs: Number of epochs for training.
        :param lr: Learning rate for the optimizer.
        :param optimizer_name: Name of the optimizer to use.
        :param optimizer_params: Parameters for the optimizer.
        :param device: Device to use for training (CPU or GPU).
        :param verbose: Verbosity level for training.
        :param time_start_index: Start index for the input sequence.
        :return: Trained model.
        """
        model = self

        X_valid, y_valid = validation_data
        dataset_train = torch.utils.data.TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        iterator_train = torch.utils.data.DataLoader(
            dataset_train, batch_size=batch_size)
        dataset_valid = torch.utils.data.TensorDataset(
            torch.tensor(X_valid, dtype=torch.float32),
            torch.tensor(y_valid, dtype=torch.float32),
        )
        iterator_valid = torch.utils.data.DataLoader(
            dataset_valid, batch_size=batch_size)

        optimizer_params = optimizer_params if optimizer_params is not None else {}

        if optimizer_name == 'adam':
            optimizer = optim.Adam(
                model.parameters(), lr=lr, **optimizer_params)
        elif optimizer_name == 'sgd':
            optimizer = optim.SGD(
                model.parameters(), lr=lr, **optimizer_params)
        elif optimizer_name is None:
            optimizer = self.optimizer
            # Update the learning rate
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        else:
            raise ValueError(
                "Unsupported optimizer: {}".format(optimizer_name))

        # Binary cross-entropy loss for binary classification
        # or MSE loss for regression tasks
        # Please note that the model should output logits, not probabilities
        if not self._regression:
            criterion = nn.BCEWithLogitsLoss()
        elif self._regression:
            criterion = nn.MSELoss()
        max_seq_len = X_train.shape[1]  # Number of timesteps

        for epoch in range(epochs):
            for length in range(1, max_seq_len + 1):
                train_out = self.train_step(
                    iterator_train,
                    batch_size=batch_size,
                    device=device,
                    criterion=criterion,
                    optimizer=optimizer,
                    length=length,
                    time_start_index=time_start_index
                )

            if verbose:
                self.report(y=y_train, epoch=epoch, training=True, **train_out)

            if X_valid is not None:
                valid_out = self.valid_step(
                    iterator_valid,
                    criterion=criterion,
                    batch_size=batch_size,
                    device=device,
                    # The data is padded, so we need to provide the length
                    length=None,
                    time_start_index=time_start_index
                )
                if verbose:
                    self.report(y=y_valid, epoch=epoch,
                                training=False, **valid_out)

            if verbose:
                print('-' * 50)

        return model

    def summary(self, input_size):
        """
        Print the summary of the model architecture.

        :param input_size: Size of the input data.
        :return: None
        """
        x = torch.zeros(input_size)
        print(f"{'Layer':<25} {'Input Shape':<25} {'Output Shape':<25} {'Param #':<15}")
        print("=" * 90)

        input_shape = x.size()
        rnn_layer_count = 0
        for i, layer in enumerate(self.layers):
            if isinstance(layer, (nn.RNNCell, nn.LSTMCell, nn.GRUCell)):
                output_shape = (input_shape[0], layer.hidden_size)
                layer_name = f"{layer.__class__.__name__}-{rnn_layer_count} ({self.config['rnn_type']})"
                rnn_layer_count += 1
            elif isinstance(layer, nn.Linear):
                output_shape = (input_shape[0], layer.out_features)
                layer_name = "Linear"
            else:
                output_shape = input_shape
                layer_name = layer.__class__.__name__

            num_params = sum(p.numel() for p in layer.parameters())
            print(
                f"{layer_name:<25} {str(input_shape):<25} {str(output_shape):<25} {num_params:<15}")
            input_shape = output_shape

        print("=" * 90)
        print(f"Total params: {sum(p.numel() for p in self.parameters()):<15}")
        print("=" * 90)

    def device(self):
        return next(self.parameters()).device


# ---------------------------------------------------------------------------
# ThresholdedRNN: a wrapper that shifts the decision threshold in logit space.
#
# The DiCE library's PyTorch gradient backend uses a hard-coded decision
# threshold of 0.5 to decide the "factual" class for a student when
# generating counterfactuals.  When we want our counterfactuals to reflect
# a different threshold (e.g. 0.793, selected via cost-weighted analysis on
# the validation set), we cannot change DiCE's internal 0.5.  Instead we
# transform the model's output so that the value which *used to* be the
# threshold of interest now maps to exactly 0.5.
#
# Mathematically:
#
#     g(x) = sigmoid( logit(f(x)) - logit(tau) )
#
# where f(x) is the original model's predicted probability and tau is the
# desired threshold.  This transformation
#   - is monotonic (preserves the ordering of students by risk);
#   - maps f(x) = tau to g(x) = 0.5 exactly;
#   - always returns a valid probability in (0, 1), so DiCE's internal
#     cross-entropy loss remains well-defined everywhere;
#   - reduces to the identity when tau = 0.5 (since logit(0.5) = 0),
#     giving us a zero-cost backward-compatibility guarantee.
#
# We implement the shift by operating on *logits*, not on probabilities.
# This matters for numerical stability: the base model's pred_logits()
# returns raw logits, and subtracting a constant from a logit is a single
# cheap operation that stays numerically well-behaved for any logit
# magnitude, whereas probability-space arithmetic can underflow near 0 or 1.
# ---------------------------------------------------------------------------
class ThresholdedRNN(nn.Module):
    """Wraps an RNN model so that DiCE's 0.5 cutoff behaves as `threshold`.

    Parameters
    ----------
    base_model : RNN
        The trained RNN whose decision boundary we want to shift.  The
        wrapper holds a reference to this model; it does not copy weights.
    threshold : float in (0, 1)
        The threshold (in the base model's probability space) that should
        map to 0.5 in the wrapper's output.  Must be strictly between 0
        and 1 — values at the endpoints would require an infinite shift.

    Notes
    -----
    The wrapper's `forward` method returns *probabilities*, not logits,
    because this is the shape that DiCE's PyTorch backend expects when
    pointed at a binary-classification model.  If you need the raw
    (shifted) logits for a different caller, see `pred_shifted_logits`.
    """

    def __init__(self, base_model, threshold=0.5):
        super().__init__()
        # Guard against thresholds that would make the logit shift
        # infinite.  A user who wants tau = 0 or tau = 1 really wants
        # every student in one class, which is a degenerate case that
        # DiCE cannot produce meaningful counterfactuals for anyway.
        if not (0.0 < threshold < 1.0):
            raise ValueError(
                f"threshold must lie strictly between 0 and 1, "
                f"got {threshold}."
            )

        self.base_model = base_model
        self.threshold = float(threshold)

        # Pre-compute the logit of the threshold once at construction time.
        # This is a single scalar that we subtract from every output logit.
        # For threshold = 0.5 this evaluates to 0, so the wrapper does
        # nothing; for threshold = 0.793 it is approximately 1.3438.
        #
        # We use torch.logit here (not math.log) so the value participates
        # in the autograd graph cleanly if ever needed, and so it lives on
        # the same device as the model's parameters when we move it.
        shift = torch.logit(torch.tensor(self.threshold, dtype=torch.float32))
        # Register as a buffer rather than a parameter: we don't want
        # torch.save/load treating this as something to be optimized, but
        # we do want it moved by `.to(device)` along with everything else.
        self.register_buffer("_logit_shift", shift)

    def forward(self, x, length=None, start_index=0):
        """Compute the wrapped probability for input `x`.

        The signature matches the base RNN's `forward` so that callers
        who already pass `length` or `start_index` to the base model
        can switch to the wrapper without changing their call sites.
        DiCE itself calls `model(x)` with positional-only args, so only
        the first parameter is used in that pathway.
        """
        # Delegate to the base model's logit computation.  We deliberately
        # reuse pred_logits rather than calling base_model.forward(), because
        # forward() applies sigmoid internally and would force us to invert
        # it to get back to logit space — a round-trip that loses precision
        # and adds numerical noise.
        logits = self.base_model.pred_logits(
            x, length=length, start_index=start_index)

        # pred_logits can return a 3D tensor (batch, timesteps, 1) when the
        # RNN outputs a sequence.  The base model's pred_prob_logits handles
        # this by taking the last timestep; we mirror that behaviour here.
        if logits.dim() > 2:
            logits = logits[:, -1, :]

        # The mathematical heart of the wrapper: shift the logit by the
        # chosen threshold's logit, then convert back to a probability.
        # torch.sigmoid is numerically stable for any real input.
        shifted_logits = logits - self._logit_shift
        wrapped_probs = torch.sigmoid(shifted_logits)
        return wrapped_probs

    def pred_shifted_logits(self, x, length=None, start_index=0):
        """Return the shifted logits directly, for callers that want them.

        This is not used by DiCE but is provided for completeness and
        for sanity-checking scripts that want to compare the wrapper's
        internal logits to the base model's.
        """
        logits = self.base_model.pred_logits(
            x, length=length, start_index=start_index)
        if logits.dim() > 2:
            logits = logits[:, -1, :]
        return logits - self._logit_shift

    # -----------------------------------------------------------------
    # Delegation methods.
    #
    # DiCE itself only ever calls `forward` on the wrapper, which is
    # where the logit shift happens.  But the surrounding pipeline --
    # specifically, the post-counterfactual code that records per-sample
    # predictions and probabilities -- calls methods like pred_prob_logits,
    # predict, predict_proba, and predict_logits on the model object.
    # Without these delegation methods the pipeline crashes with
    # AttributeError after DiCE's own work is already complete.
    #
    # The delegation target is the *base* model, not the wrapper's
    # shifted output.  This is the right semantic choice because
    # downstream code asks the model "what probability does this student
    # have?" and expects an answer in the original probability space, not
    # in the shifted space the wrapper uses only to trick DiCE's 0.5
    # cutoff into landing at the right place.  The threshold argument
    # carries through unchanged so that callers can still request binary
    # predictions at whatever threshold they like; when no threshold is
    # supplied we default to the wrapper's own threshold, which gives
    # downstream code the "natural" behaviour for the operating point
    # the user selected.
    # -----------------------------------------------------------------
    def pred_prob_logits(self, X, length=None, time_start_index=0,
                         threshold=None):
        """Delegate to the base model; default threshold is the wrapper's.

        The wrapper's job is to make DiCE think the decision boundary is
        at 0.5 when it is really at self.threshold in the base model's
        probability space.  Outside of DiCE, code that asks for
        predictions or probabilities expects answers in the base model's
        space, not in the wrapper's shifted space.  Hence the delegation.
        """
        # When the caller does not specify a threshold, use the wrapper's
        # own threshold.  This makes the wrapper act as a faithful stand-in
        # for "the same model operated at threshold self.threshold" --
        # which is what downstream code expects after construction.
        if threshold is None:
            threshold = self.threshold
        return self.base_model.pred_prob_logits(
            X, length=length, time_start_index=time_start_index,
            threshold=threshold)

    def predict(self, X, length=None, time_start_index=0, threshold=None):
        """Binary classification at the wrapper's threshold by default."""
        if threshold is None:
            threshold = self.threshold
        return self.base_model.predict(
            X, length=length, time_start_index=time_start_index,
            threshold=threshold)

    def predict_proba(self, X, length=None, time_start_index=0,
                      threshold=None):
        """Original-space probabilities (threshold does not affect them)."""
        # Probabilities are threshold-independent, but the RNN's
        # predict_proba signature accepts the argument, so we pass it
        # through unchanged for API compatibility.
        return self.base_model.predict_proba(
            X, length=length, time_start_index=time_start_index,
            threshold=threshold)

    def predict_logits(self, X, length=None, time_start_index=0,
                       threshold=None):
        """Raw logits from the base model (threshold-independent)."""
        return self.base_model.predict_logits(
            X, length=length, time_start_index=time_start_index,
            threshold=threshold)

    def device(self):
        """Delegate to the base model, matching the RNN class's convention."""
        return self.base_model.device()


def build_model(
        input_shape, layer_configs, optimizer_name='adam', optimizer_params=None,
        regression=False
):
    """
    Build the RNN model.

    :param input_shape: Shape of the input data (timesteps, features).
    :param layer_configs: Configuration for the RNN layers.
    :param optimizer_name: Name of the optimizer to use.
    :param optimizer_params: Parameters for the optimizer.
    :param regression: Whether the model is for regression or classification.
    :return: RNN model.
    """
    model = RNN(input_shape, layer_configs, optimizer_name,
                optimizer_params, regression)
    return model


class RNN_Experiment(Experiment):
    _model_short_name = 'rnn'
    _model_full_name = 'Recurrent Neural Network'

    # For hyperparameter tuning
    sweep_config = SWEEP_CONFIG

    def __init__(self, random_seed=GLOBAL_RANDOM_SEED, use_wandb=False):
        super().__init__(random_seed=random_seed,
                         use_wandb=use_wandb,
                         sweep_config=RNN_Experiment.sweep_config)
        RNN_Experiment._use_wandb = use_wandb

    @staticmethod
    def build_fit_predict_test_rnn(
            load_datasets_from_pkl=False,
            X_train=None,
            y_train=None,
            X_test=None,
            X_validation=None,
            y_validation=None,
            index=None,
            random_seed=None,
            config=None,
            X_train_to_eval=None,
            y_train_to_eval=None,
            epsilon=TRIVIAL_NUMBER,
            is_training_phase=True,
            pred_threshold=0.5,
            **kwargs
    ):
        """
        Build, fit, and predict using the RNN model.

        :param load_datasets_from_pkl: Whether to load datasets from a pickle file.
        :param X_train: Training data.
        :param y_train: Training labels.
        :param X_test: Test data.
        :param X_validation: Validation data.
        :param y_validation: Validation labels.
        :param index: Index for the experiment.
        :param random_seed: Random seed for reproducibility. (Deprecated; use the global seed)
        :param config: Configuration for the model.
        :param X_train_to_eval: Training data for evaluation.
        :param y_train_to_eval: Training labels for evaluation.
        :param epsilon: Small value to avoid division by zero.
        :param is_training_phase: Whether the model is in the training phase.
        :param pred_threshold: Threshold for binary classification.
        :param kwargs: Additional arguments.
        :return: Tuple of model, predictions, index, training metric, validation metric.
        """
        if load_datasets_from_pkl:
            # Load data from the local directory
            arg_pkl_fpath = config['arg_pkl_fpath']
            index = config['index']
            config = config['config']
            args = dill.load(open(arg_pkl_fpath, 'rb'))

            X_train, y_train, X_test, X_validation, y_validation, \
                _, random_seed = args

        # "index" is not used in the RNN model
        X_train_subset = X_train.copy()
        X_test_subset = X_test.copy()
        X_validation_subset = X_validation.copy()
        y_train = y_train.copy()
        y_validation = y_validation.copy()

        experiment_config = kwargs.get('experiment_config', None)
        experiment_id, regressor_flag, length = -1, False, index
        if experiment_config is not None:
            experiment_id = experiment_config['experiment_id']
            if experiment_id == 1:
                # X_{t-k:t-1} -> X_{t}  # 1-step ahead prediction.
                regressor_flag, length = True, None  # Regression task
                t = index - 1
                k = experiment_config.get('len_sequence', 1)
                st, ed = max(0, t - k), t

                X_train_subset = X_train[:, st:ed]
                y_train = X_train[:, ed]

                X_validation_subset = X_validation[:, st:ed]
                y_validation = X_validation[:, ed]

                X_test_subset = X_test[:, st:ed]

                if X_train_to_eval is not None:
                    y_train_to_eval = X_train_to_eval.copy()[:, ed]
                    X_train_to_eval = X_train_to_eval.copy()[:, st:ed]

        rnn_model, newly_flag = None, False
        if "reuse_model" in kwargs and kwargs["reuse_model"]:
            # Reuse the model from the previous experiment
            rnn_model = kwargs["model"]

        if rnn_model is None and is_training_phase:  # Initialize the RNN model
            newly_flag = True
            # Let the RNN model handle the time steps
            input_shape = (X_train.shape[1], X_train.shape[2])

            rnn_model = RNN_Experiment.get_model(
                # random_seed,
                config=config,
                input_shape=input_shape,
                regression=regressor_flag
            )

        if is_training_phase:
            if config is not None:
                # Default value when config is provided but epochs is absent
                epochs = config.get('epochs', TRAINING_CONFIG['epochs'])
                # Default value when config is provided but batch_size is absent
                batch_size = config.get(
                    'batch_size', TRAINING_CONFIG['batch_size'])
            else:
                # Default value when config is not provided
                epochs = TRAINING_CONFIG['epochs']
                # Default value when config is not provided
                batch_size = TRAINING_CONFIG['batch_size']

            if newly_flag or not ("predict_only_if_exists" in kwargs
                                  and kwargs["predict_only_if_exists"]):
                rnn_model.fit(X_train_subset,
                              y_train,
                              verbose=1,
                              epochs=epochs,
                              batch_size=batch_size,
                              validation_data=(X_validation_subset, y_validation))
        else:
            if not hasattr(rnn_model, '_regression'):
                rnn_model._regression = regressor_flag

        model_predictions, _, _ = rnn_model.pred_prob_logits(
            X_test_subset, length=length, threshold=pred_threshold)

        # Predict using the model on the training data
        if X_train_to_eval is not None and y_train_to_eval is not None:
            # Evaluate the model on the given training data.
            # The data is used for the evaluation only, helping us focus on
            # the performance of the model on the selected timestep indexed by "index".
            predictions_train, _, _ = rnn_model.pred_prob_logits(
                X_train_to_eval, length=length, threshold=pred_threshold)

            if experiment_id == 1:
                # compute mape
                metric_train = np.mean(
                    np.abs(
                        (y_train_to_eval - predictions_train.detach().numpy())
                        / (y_train_to_eval + epsilon)))
            else:
                metric_train = sklearn.metrics.accuracy_score(
                    y_train_to_eval,
                    predictions_train.detach().numpy())
        else:
            predictions_train, _, _ = rnn_model.pred_prob_logits(
                X_train_subset, length=length, threshold=pred_threshold)
            if experiment_config is not None and experiment_id == 1:
                # metric_train = sklearn.metrics.root_mean_squared_error(
                #     y_train, predictions_train.detach().numpy())
                # Compute mape
                metric_train = np.mean(
                    np.abs((y_train - predictions_train.detach().numpy()) /
                           (y_train + epsilon)))
            else:
                metric_train = sklearn.metrics.accuracy_score(
                    y_train, predictions_train)

        # Predict using the model on the validation subset
        predictions_valid, _, _ = rnn_model.pred_prob_logits(
            X_validation_subset, length=length, threshold=pred_threshold)

        if experiment_id == 1:
            # Compute mape
            metric_valid = np.mean(
                np.abs((y_validation - predictions_valid.detach().numpy()) /
                       (y_validation + epsilon)))
        else:
            metric_valid = sklearn.metrics.accuracy_score(
                y_validation,
                predictions_valid.detach().numpy())

        return rnn_model, model_predictions, index, predictions_train, metric_train, \
            predictions_valid, metric_valid

    @staticmethod
    def get_model(
        # random_seed,
        config,
        **kwargs
    ):
        rnn_model = None
        if "reuse_model" in kwargs and kwargs["reuse_model"]:
            # Reuse the model from the previous experiment
            rnn_model = kwargs["model"]

        if rnn_model is None:
            # Initialize the neural network model
            optimizer_name = config.get('optimizer_name', 'adam')
            # optimizer_params = config.get('optimizer_params', dict())
            lr = config.get('lr', 0.001)
            optimizer_params = {
                'lr': lr
            }

            rnn_units = config.get('rnn_units', [16, 16])
            rnn_activation = config.get('rnn_activation', 'relu')
            dense_units = config.get('dense_units', [0])
            dense_activation = config.get('dense_activation', 'relu')
            l1_reg = config.get('l1_reg', 0.00)
            l2_reg = config.get('l2_reg', 0.00)
            dropout_rate = config.get('dropout_rate', None)
            bidirectional = config.get('bidirectional', False)
            input_shape = kwargs['input_shape']

            network_config = {
                'input_shape': input_shape,
                'rnn_type': config['rnn_type'],
                'rnn_units': rnn_units,
                'rnn_activations': rnn_activation,
                'dense_units': dense_units,
                'dense_activation': dense_activation,
                'batch_norm': False,
                'l1_reg': l1_reg,
                'l2_reg': l2_reg,
                'dropout_rate': dropout_rate,
                'output_units': 1,
                'optimizer_name': optimizer_name,
                'optimizer_params': optimizer_params,
                'bidirectional': bidirectional
            }

            rnn_model = build_model(input_shape=input_shape,
                                    layer_configs=network_config,
                                    optimizer_name=optimizer_name,
                                    optimizer_params=optimizer_params,
                                    regression=kwargs.get('regression', False))

            rnn_model.summary(kwargs['input_shape'])

        return rnn_model

    @classmethod
    def build_fit_predict_test(
            cls,
            load_datasets_from_pkl=False,
            X_train=None,
            y_train=None,
            X_test=None,
            X_validation=None,
            y_validation=None,
            index=None,
            random_seed=GLOBAL_RANDOM_SEED,
            config=None,
            cv=None,
            experiment_config=None,
            pred_threshold=0.5,
            **kwargs
    ):
        if cv is None:
            X_train = X_train.copy()
            y_train = y_train.copy()
            X_validation = X_validation.copy()
            y_validation = y_validation.copy()

            X_train_to_eval = X_train
            y_train_to_eval = y_train
            X_valid = X_validation
            y_valid = y_validation
            X_test_to_eval = X_test

            experiment_id, predict_only_if_exists = -1, True
            if experiment_config is not None:
                experiment_id = experiment_config['experiment_id']
            if experiment_id in [1, -2]:
                predict_only_if_exists = False

            # NOTE: The model is reused for evaluation, because traininig
            # is done only once on the full training data. Here, we do not
            # use the cross-validation iterator. It is currently true for classification.
            # If we do regression, set "predict_only_if_exists" to False.
            # However, "predict_only_if_exists" can be forced to False, if experiment_id is -2.
            other_kwargs = {
                'reuse_model': True,
                'model': kwargs['model'],
                'predict_only_if_exists': predict_only_if_exists,
                'experiment_config': experiment_config,
                'is_training_phase': kwargs['is_training_phase']
            }
            if 'rnn_type' not in config:
                config['rnn_type'] = experiment_config['model_type']

            # Train the model
            rnn_model, model_predictions_on_test, _, \
                model_predictions_on_train, metric_train, \
                model_predictions_on_valid, metric_valid = \
                cls.build_fit_predict_test_rnn(
                    False, X_train, y_train, X_test_to_eval,
                    X_valid, y_valid,
                    index, random_seed=random_seed, config=config,
                    X_train_to_eval=X_train_to_eval,
                    y_train_to_eval=y_train_to_eval,
                    pred_threshold=pred_threshold,
                    **other_kwargs
                )

            # Treat model predictions as lists for returning the results
            # in the same format as the cross-validation iterator
            model_predictions_list = model_predictions_on_test
            model_predictions_list_train = model_predictions_on_train
            metric_train_list = metric_train
            metric_valid_list = metric_valid
            models = rnn_model
        else:
            raise RuntimeError("Cross-validation is not supported yet.")

        return models, model_predictions_list, index, model_predictions_list_train, \
            metric_train_list, model_predictions_on_valid, metric_valid_list


# Register the RNN model for serialization
# torch.serialization.add_safe_globals([RNN])
# torch.serialization.add_safe_globals([set, defaultdict, dict, list, tuple])
# # Get all the classes in the torch.nn module and add them to the safe globals
# classes = []
# for module in [torch.nn, torch.optim]:
#     classes.extend(inspect.getmembers(module, inspect.isclass))
# class_objs = [class_obj for _, class_obj in classes]
# torch.serialization.add_safe_globals(class_objs)


def example_train_test(use_wandb=False, wandb_api_key=None, project=None):
    # Example usage of the RNN_Experiment class
    rnn_exp = RNN_Experiment(use_wandb=use_wandb)
    rnn_exp.train_test_model_given_years_of_data(
        years='2021-2022',
        use_wandb=use_wandb,
        feature_group='all',
        wandb_API_KEY=wandb_api_key,
        project=project,
    )


def example_eval_test(model_timestamp):
    rnn_exp = RNN_Experiment(use_wandb=False)
    rnn_exp.eval_model_given_years_of_data(
        years='2021-2022',
        model_timestamp=model_timestamp,
        feature_group='all',
        # hostname_in_extension='sa'
    )


def example_explain_shap(model_timestamp, num_features_option=5,
                         sample_size_shap=None):
    """Generate SHAP explanations for a saved model.

    Parameters
    ----------
    model_timestamp : str
        Identifies the trained model to explain.
    num_features_option : int
        Prefix length controlling how many features the explanation sees.
        See example_explain_cf for the semantics of this value.
    sample_size_shap : int, optional
        Number of Monte Carlo samples Gradient SHAP uses to estimate
        each Shapley value.  Larger values give more precise attributions
        at the cost of computation time.  If None, falls back to the
        project default DEFAULT_SAMPLE_SIZE_SHAP from config.py.
    """
    from config import DEFAULT_SAMPLE_SIZE_SHAP
    if sample_size_shap is None:
        sample_size_shap = DEFAULT_SAMPLE_SIZE_SHAP

    rnn_exp = RNN_Experiment(use_wandb=False)
    rnn_exp.explain_model_shap_given_years_of_data(
        years='2021-2022',
        model_timestamp=model_timestamp,
        feature_group='all',
        # hostname_in_extension='sa',
        # list(range(36, 42)),  # list(range(27, 43)), #[5, 10],
        num_features_option=num_features_option,
        sample_size_shap=sample_size_shap,
    )


def example_explain_cf(model_timestamp, num_features_option=5,
                       pred_threshold=0.5, sample_size_cf=None):
    """Generate counterfactual explanations for a saved model.

    Parameters
    ----------
    model_timestamp : str
        Identifies the trained model to explain.
    num_features_option : int
        Prefix length controlling how many features the explanation sees.
        A positive integer means "use that many features".  -1 means
        "use the project default (Num_FEATURES_TO_EXPLAIN in config.py)".
        0 means "explain at every prefix length step by step" (expensive).
    pred_threshold : float in (0, 1)
        Decision threshold at which DiCE's 0.5-based counterfactual search
        should operate.  When this differs from 0.5, explain_model_cf
        wraps the base RNN with ThresholdedRNN so that DiCE's internal
        0.5 corresponds to pred_threshold in the base model's
        probability space.
    sample_size_cf : int, optional
        Number of counterfactuals DiCE generates per student (called
        total_CFs inside DiCE).  If None, falls back to the project
        default DEFAULT_SAMPLE_SIZE_CF from config.py.
    """
    # Lazy import so we don't force config.py to be loaded for callers
    # that only want the training/eval modes.
    from config import DEFAULT_SAMPLE_SIZE_CF
    if sample_size_cf is None:
        sample_size_cf = DEFAULT_SAMPLE_SIZE_CF

    rnn_exp = RNN_Experiment(use_wandb=False)
    rnn_exp.explain_model_cf_given_years_of_data(
        years='2021-2022',
        model_timestamp=model_timestamp,
        feature_group='all',
        # Previously this was hardcoded to 5, which silently ignored any
        # value the caller supplied.  Now the parameter flows through.
        num_features_option=num_features_option,
        # hostname_in_extension='sa',
        pred_threshold=pred_threshold,
        total_CFs=sample_size_cf,
    )


def main():
    description = """
    Command Line Interface for RNN Torch Experiment
    This script allows you to run RNN Torch experiments for training, evaluation,
    SHAP explanation, and counterfactual explanation from the command line."""

    epilog = \
        """
    Default configuration is stored in config.py. 
    Hyperparameters for the RNN model can be set in hyperparameters.py.

    Example of usage:
        1. Train the model without Weights & Biases logging:
            python rnn_torch.py train
        
        2. Train the model with Weights & Biases logging:
            python rnn_torch.py train --use_wandb --wandb_api_key YOUR_API_KEY --wandb_project YOUR_PROJECT_NAME
        
            NOTE: If you have provided the API_KEY and PROJECT_NAME in config.py, you can omit the --wandb_api_key and --wandb_project arguments.

        3. Evaluate the model:
            python rnn_torch.py eval --model_timestamp TIMESTAMP

            NOTE: The TIMESTAMP should be the timestamp of the model that has been saved in a subfolder 
            in the parent folder "model/rnn/".

        4. Generate SHAP explanations:
            python rnn_torch.py explain_shap --model_timestamp TIMESTAMP --prefix_length 5

            NOTE: The TIMESTAMP should be the timestamp of the model that has been saved in a subfolder
            in the parent folder "model/rnn/".
        
        python rnn_torch.py eval --model_timestamp _2025_06_08_23_28_48.761485
        python rnn_torch.py explain_shap --model_timestamp _2025_06_08_23_28_48.761485
        python rnn_torch.py explain_cf --model_timestamp _2025_06_08_23_28_48.761485
    """

    parser = argparse.ArgumentParser(
        description=description, epilog=epilog, formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument('mode', choices=['train', 'eval', 'explain_shap', 'explain_cf'],
                        help="Mode to run. Choose one from:\n"
                        "  'train'        : Train the model\n"
                        "  'eval'         : Evaluate the model\n"
                        "  'explain_shap' : Generate SHAP explanations\n"
                        "  'explain_cf'   : Generate counterfactual explanations")

    parser.add_argument('--model_timestamp', type=str, default=None, required=False,
                        help="Model timestamp for evaluation or explanation modes.")
    # wandb support is optional
    parser.add_argument('--use_wandb', action='store_true', default=False,
                        help="Use Weights & Biases for logging training. Default is False.")
    # API_KEY for wandb
    parser.add_argument('--wandb_api_key', type=str, default=None, required=False,
                        help="Weights & Biases API key for logging. Required if use_wandb is True.")
    parser.add_argument('--wandb_project', type=str, default='rnn_torch_experiment', required=False,
                        help="Weights & Biases project name. Default is 'rnn_torch_experiment'.")

    parser.add_argument('--prefix_length', type=int, default=5, required=False,
                        help="Length of the input prefix for the model to be explained. "
                             "Now used by both explain_shap and explain_cf modes. "
                             "Default is 5.")

    # Decision threshold for counterfactual explanation.  DiCE's PyTorch
    # gradient backend internally uses 0.5 as the classification cutoff.
    # When --pred_threshold differs from 0.5, explain_model_cf wraps the
    # base RNN with ThresholdedRNN so that DiCE's 0.5 corresponds to the
    # requested threshold in the base model's probability space.  This is
    # only used in explain_cf mode; the other modes ignore it.
    parser.add_argument('--pred_threshold', type=float, default=0.5, required=False,
                        help="Decision threshold for counterfactual explanation "
                             "(explain_cf mode only). Must be strictly between 0 and 1. "
                             "Default is 0.5, which reproduces the legacy behaviour.")

    # Sample-size controls for the two explanation methods.  These have
    # very different meanings despite the parallel naming: --sample_size_cf
    # is the number of counterfactuals DiCE generates per student, whereas
    # --sample_size_shap is the number of Monte Carlo samples SHAP uses
    # internally to estimate Shapley values.  Defaults are loaded lazily
    # from config.py inside the example_explain_* functions, so we leave
    # them at None here and let the inner code fall back to the config
    # value when the user doesn't override.
    parser.add_argument('--sample_size_cf', type=int, default=None, required=False,
                        help="Number of counterfactuals DiCE generates per student "
                             "(explain_cf mode only). If omitted, uses "
                             "DEFAULT_SAMPLE_SIZE_CF from config.py.")
    parser.add_argument('--sample_size_shap', type=int, default=None, required=False,
                        help="Number of Monte Carlo samples SHAP uses to estimate "
                             "each Shapley value (explain_shap mode only). Larger "
                             "values give more precise attributions at higher cost. "
                             "If omitted, uses DEFAULT_SAMPLE_SIZE_SHAP from config.py.")
    args = parser.parse_args()

    use_wandb = args.use_wandb
    if use_wandb:
        from config import API_KEY, PROJECT
        if args.wandb_api_key is None:
            if not os.getenv('WANDB_API_KEY') and API_KEY is None:
                parser.error(
                    "Weights & Biases API key is required when use_wandb is True. "
                    "Set it using --wandb_api_key or export WANDB_API_KEY in your environment."
                    "You can also set it in config.py as API_KEY."
                )
                return False
            elif os.getenv('WANDB_API_KEY'):
                args.wandb_api_key = os.getenv('WANDB_API_KEY')
            else:
                args.wandb_api_key = API_KEY

        if args.wandb_project is None:
            if not os.getenv('PROJECT_NAME') and PROJECT is None:
                parser.error(
                    "Weights & Biases project name is required when use_wandb is True. "
                    "Set it using --wandb_project or export PROJECT_NAME in your environment."
                    "You can also set it in config.py as PROJECT."
                )
                return False
            elif os.getenv('PROJECT_NAME'):
                args.wandb_project = os.getenv('PROJECT_NAME')
            else:
                args.wandb_project = PROJECT
        elif args.wandb_project == 'rnn_torch_experiment':
            if PROJECT is not None:
                args.wandb_project = PROJECT
                print(
                    f"Using project name from config.py: {args.wandb_project}")

    if args.mode == 'train':
        print("Running training...")
        example_train_test(
            use_wandb=use_wandb, wandb_api_key=args.wandb_api_key, project=args.wandb_project)
    elif args.mode == 'eval':
        if args.model_timestamp is None:
            parser.error("--model_timestamp is required for eval mode.")
        print("Running evaluation...")
        example_eval_test(args.model_timestamp)
    elif args.mode == 'explain_shap':
        if args.model_timestamp is None:
            parser.error(
                "--model_timestamp is required for explain_shap mode.")
        print(f"Running SHAP explanation "
              f"(prefix_length = {args.prefix_length}, "
              f"sample_size_shap = "
              f"{args.sample_size_shap if args.sample_size_shap is not None else 'config default'})...")
        example_explain_shap(args.model_timestamp, args.prefix_length,
                             sample_size_shap=args.sample_size_shap)
    elif args.mode == 'explain_cf':
        if args.model_timestamp is None:
            parser.error("--model_timestamp is required for explain_cf mode.")
        # Validate the threshold here rather than deep inside DiCE, so the
        # error surfaces immediately rather than after loading datasets and
        # models.  The inner ThresholdedRNN constructor raises ValueError
        # for the same out-of-range cases, but catching it early is a
        # nicer user experience when someone mistypes the flag.
        if not (0.0 < args.pred_threshold < 1.0):
            parser.error(
                f"--pred_threshold must be strictly between 0 and 1, "
                f"got {args.pred_threshold}."
            )
        print(f"Running counterfactual explanation "
              f"(prefix_length = {args.prefix_length}, "
              f"pred_threshold = {args.pred_threshold}, "
              f"sample_size_cf = "
              f"{args.sample_size_cf if args.sample_size_cf is not None else 'config default'})...")
        example_explain_cf(args.model_timestamp,
                           num_features_option=args.prefix_length,
                           pred_threshold=args.pred_threshold,
                           sample_size_cf=args.sample_size_cf)


# Automatically pick the safest way to load
if version.parse(torch.__version__) >= version.parse("2.6"):
    # Allow-list your class so the secure loader accepts it
    torch.serialization.add_safe_globals([RNN])
    torch.load = functools.partial(torch.load, weights_only=False)


if __name__ == '__main__':
    main()
    print("Finish")
