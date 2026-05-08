import os
import pandas as pd
import numpy as np

import torch
import random

pd.options.display.max_columns = None
GLOBAL_RANDOM_SEED = 0
np.random.seed(GLOBAL_RANDOM_SEED)
# tf.random.set_seed(GLOBAL_RANDOM_SEED)
random.seed(GLOBAL_RANDOM_SEED)
os.environ['PYTHONHASHSEED'] = str(GLOBAL_RANDOM_SEED)
# Set the seed for generating random numbers in PyTorch
torch.manual_seed(GLOBAL_RANDOM_SEED)

# If you're using CUDA
torch.cuda.manual_seed(GLOBAL_RANDOM_SEED)
torch.cuda.manual_seed_all(GLOBAL_RANDOM_SEED)  # if you are using multi-GPU

# For reproducibility in the operation of some functions (optional)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

TARGET_NAME = "Pass/Fail"

DATA_FOLDER_PATH = 'data/'
IMAGE_FOLDER_PATH = 'images/'
LOG_FOLDER_PATH = 'logs/'
LOG_MODEL_FOLDER_PATH = 'logs/models/'
# The index of a sample in the data
# to plot the SHAP force plot for
SAMPLE_INDEX_FOR_SHAP_PLOT = [0, 2]
# The index of a sample point to produce counterfactuals for
SAMPLE_INDEXES_FOR_CF = [0, 2]
Num_FEATURES_TO_EXPLAIN = 20  # Set to 20. -1: use all features available

# Padding value for the RNN model
RNN_PADDING_VALUE = -1

# The trivial number used in computing mean absolute percentage error
TRIVIAL_NUMBER = 0.01

DEFAULT_SAMPLE_SIZE_SHAP = 2000  # Default sample size for SHAP computation
DEFAULT_SAMPLE_SIZE_CF = 10  # Default sample size for CF computation

# WandB API key (Default)
API_KEY = None
PROJECT = 'student-performance-Temp'

TAGS = None
