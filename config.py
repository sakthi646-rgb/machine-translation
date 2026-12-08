"""
Configuration module for Machine Translation Using Encoder-Decoder Neural Network.
Defines paths, model hyperparameters, and special tokens.
"""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# File Paths
DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = MODELS_DIR / "machine_translation_model.keras"
ENCODER_PATH = MODELS_DIR / "encoder_model.keras"
DECODER_PATH = MODELS_DIR / "decoder_model.keras"
TOKENIZERS_PATH = MODELS_DIR / "tokenizers.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
PLOT_PATH = MODELS_DIR / "training_plot.png"

# Special Tokens
START_TOKEN = "<start>"
END_TOKEN = "<end>"

# Model Hyperparameters
EMBEDDING_DIM = 128
LSTM_UNITS = 256
BATCH_SIZE = 16
EPOCHS = 70
LEARNING_RATE = 0.0025
TEST_SPLIT = 0.15
RANDOM_STATE = 42
MAX_GEN_LEN = 25
DROPOUT_RATE = 0.1
PATIENCE = 15

