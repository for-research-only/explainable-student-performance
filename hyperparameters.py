# For hyperparameter tuning
# Hyperparameters for training the model
TRAINING_CONFIG = {
    'epochs': 2000,  # Default value for quick test
    'batch_size': 32,
    'optimizer': 'adam',
    'optimizer_params': {
        'learning_rate': 0.001,
    },
}

SWEEP_CONFIG = {
    'method': 'grid',
    'metric': {
        'name': "weighted_accuracy",
        'goal': 'maximize'
    },
    'parameters': {
        'optimizer': {
            'values': [
                # 'adam', 'sgd', 'rmsprop',
                TRAINING_CONFIG['optimizer']
            ]
        },
        # Learning rate
        'lr': {
            # 'values': [0.001, 0.01, 0.1]
            # Default
            'values': [TRAINING_CONFIG['optimizer_params']['learning_rate']]
        },
        'epochs': {
            # 'values': [800, 1000, 5000, 8000]
            # 'values': [5000]
            'values': [TRAINING_CONFIG['epochs']]  # Default
        },
        'batch_size': {
            'values': [TRAINING_CONFIG['batch_size']]  # Default
        },
        'rnn_units': {
            'values': [
                # [8], [16],
                # [32],
                # [56],
                # [64],
                # [72],
                # [96],
                # [128],
                # [8, 8],
                # [8, 8, 8],
                [16, 16],
                # [24, 24]
            ]
        },
        'rnn_type': {
            # 'values': ['RNN', 'GRU']
            'values': ['GRU']
        },
        # 'rnn_activation': {
        #     'values': ['relu', 'tanh', 'elu']
        # },
        # 'dense_units': {
        #     # 'values': [[8]]
        #     'values': [[0], [8], [16]]
        # },
        # 'dense_activation': {
        #     # 'values': ['elu']
        #     'values': ['relu', 'tanh']
        # },
        'bidirectional': {
            'values': [
                # False,
                True
            ]
        },
        'l1_reg': {
            'values': [0,
                       # 0.1, 0.2, 0.3, 0.4, 0.5,
                       # 0.6, 0.7, 0.8, 0.9, 1.0,
                       # 1e-4, 2e-4, 3e-4, 4e-4, 5e-4,
                       # 6e-4, 7e-4, 8e-4, 9e-4, 1e-3,
                       # 0.001, 0.002, 0.003, 0.004, 0.005,
                       # 0.006, 0.007, 0.008, 0.009, 0.01,
                       # 0.02, 0.03,0.05,
                       # 0.07
                       ]
        },
        'l2_reg': {
            'values': [0,
                       # 0.1, 0.2, 0.3, 0.4, 0.5,
                       # 0.6, 0.7, 0.8, 0.9, 1.0,
                       # 1e-4, 2e-4, 3e-4, 4e-4, 5e-4,
                       # 6e-4, 7e-4, 8e-4, 9e-4, 1e-3,
                       # 0.001, 0.002, 0.003, 0.004, 0.005,
                       # 0.006, 0.007, 0.008, 0.009, 0.01,
                       # 0.02, 0.03,0.05,
                       # 0.07
                       ]
        },

    }
}
