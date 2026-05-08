import torch
import torch.nn as nn


class CustomRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size, cell_type='RNN', activation='tanh'):
        super(CustomRNNCell, self).__init__()

        # Select the cell type based on the configuration
        cell_type = cell_type.upper()
        if cell_type == 'RNN':
            self.rnn_cell = nn.RNNCell(
                input_size, hidden_size, nonlinearity=activation)
        elif cell_type == 'LSTM':  # LSTM does not support parameter nonlinearity
            self.rnn_cell = nn.LSTMCell(input_size, hidden_size)
        elif cell_type == 'GRU':  # GRU does not support parameter nonlinearity
            self.rnn_cell = nn.GRUCell(input_size, hidden_size)
        else:
            raise ValueError(f"Unsupported cell type: {cell_type}")

        self.cell_type = cell_type
        self.hidden_size = hidden_size

    def forward(self, x, length=None):
        """
        Forward pass through the RNN cell.
        
        :param x: Input tensor of shape (batch_size, seq_len, input_size)
        :param length: Optional tensor of shape (batch_size,) indicating the length of each sequence.
                       If provided, the RNN will only process up to this length.
        :return: Output tensor of shape (batch_size, seq_len, hidden_size)
        """
        # x: (batch_size, seq_len, input_size)
        # If length is provided, assume X[:, j,:] equals the predefined padding value for all j > length
        # If length is not provided, assume there is no padding and use all timesteps
        batch_size, seq_len, _ = x.size()

        # Initialize hidden states (and cell states for LSTM)
        hidden = torch.zeros(batch_size, self.hidden_size, device=x.device)
        if self.cell_type == 'LSTM':
            cell_state = torch.zeros(
                batch_size, self.hidden_size, device=x.device)

        output = list()
        # Manually loop over each timestep
        length = length if length is not None else seq_len
        for t in range(length):
            if self.cell_type == 'LSTM':
                hidden, cell_state = self.rnn_cell(
                    x[:, t, :], (hidden, cell_state))
            else:
                hidden = self.rnn_cell(x[:, t, :], hidden)
            output.append(hidden)

        # Stack the output list to a tensor along the sequence dimension
        output = torch.stack(output, dim=1)
        return output
