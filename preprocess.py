"""
Data preprocessing pipeline for Machine Translation Using Encoder-Decoder Neural Network.
Handles text normalization, tokenization, vocabulary mapping, sequence padding,
and artifact serialization.
"""

import re
import pickle
from typing import Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils.config import (
    DATASET_PATH,
    TOKENIZERS_PATH,
    START_TOKEN,
    END_TOKEN,
    TEST_SPLIT,
    RANDOM_STATE
)


def clean_english(text: str) -> str:
    """Clean English text: lowercase, remove special characters, normalize whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Remove characters other than letters, numbers, apostrophes, and spaces
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_tamil(text: str) -> str:
    """Clean Tamil text: preserve Tamil Unicode block and alphanumeric characters."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    # Tamil Unicode block: \u0B80-\u0BFF. Keep Tamil characters, letters, numbers, spaces
    text = re.sub(r"[^\u0B80-\u0BFFa-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """Load raw dataset from CSV file."""
    path = filepath or DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")
    
    df = pd.read_csv(path, encoding="utf-8")
    if "english" not in df.columns or "tamil" not in df.columns:
        raise ValueError("Dataset must contain 'english' and 'tamil' columns.")
    
    # Drop empty or null rows
    df = df.dropna(subset=["english", "tamil"]).reset_index(drop=True)
    return df


def preprocess_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply text cleaning to English and Tamil columns.
    Appends <start> and <end> tokens to target Tamil sentences.
    """
    cleaned_df = pd.DataFrame()
    cleaned_df["english"] = df["english"].apply(clean_english)
    cleaned_df["tamil_raw"] = df["tamil"].apply(clean_tamil)
    
    # Filter out empty strings
    cleaned_df = cleaned_df[(cleaned_df["english"] != "") & (cleaned_df["tamil_raw"] != "")].reset_index(drop=True)
    
    # Append special tokens for Seq2Seq teacher forcing
    cleaned_df["tamil"] = cleaned_df["tamil_raw"].apply(
        lambda s: f"{START_TOKEN} {s} {END_TOKEN}"
    )
    return cleaned_df


def create_tokenizers(
    eng_sentences: list,
    tam_sentences: list
) -> Tuple[Tokenizer, Tokenizer]:
    """
    Create and fit Keras Tokenizers for English and Tamil.
    Custom filter list ensures <start> and <end> tokens are preserved.
    """
    # Exclude '<' and '>' from filters to preserve <start>, <end>, and <unk>
    custom_filters = '!"#$%&()*+,-./:;=?@[\\]^_`{|}~\t\n'
    
    eng_tokenizer = Tokenizer(filters=custom_filters, lower=True, oov_token="<unk>")
    eng_tokenizer.fit_on_texts(eng_sentences)
    
    tam_tokenizer = Tokenizer(filters=custom_filters, lower=False, oov_token="<unk>")
    tam_tokenizer.fit_on_texts(tam_sentences)
    
    return eng_tokenizer, tam_tokenizer


def prepare_sequences(
    df: pd.DataFrame,
    eng_tokenizer: Tokenizer,
    tam_tokenizer: Tokenizer,
    max_eng_len: Optional[int] = None,
    max_tam_len: Optional[int] = None
) -> Dict[str, Any]:
    """
    Convert text sentences into padded sequence matrices for Seq2Seq training.
    
    Returns:
        Dictionary containing:
        - encoder_inputs: padded English integer sequences
        - decoder_inputs: Tamil sequences without the trailing <end> token
        - decoder_targets: Tamil sequences without the leading <start> token
        - max_eng_len: maximum length of English sentences
        - max_tam_len: maximum length of Tamil sentences
        - eng_vocab_size: English vocabulary size
        - tam_vocab_size: Tamil vocabulary size
    """
    eng_seqs = eng_tokenizer.texts_to_sequences(df["english"].tolist())
    tam_seqs = tam_tokenizer.texts_to_sequences(df["tamil"].tolist())
    
    # Calculate sequence lengths if not provided
    if max_eng_len is None:
        max_eng_len = max(len(s) for s in eng_seqs)
    if max_tam_len is None:
        max_tam_len = max(len(s) for s in tam_seqs)
    
    # Pad encoder inputs
    encoder_inputs = pad_sequences(eng_seqs, maxlen=max_eng_len, padding="post")
    
    # Pad target sequences
    padded_tam = pad_sequences(tam_seqs, maxlen=max_tam_len, padding="post")
    
    # Teacher forcing:
    # Decoder inputs: sequence from start to second-to-last token
    decoder_inputs = padded_tam[:, :-1]
    
    # Decoder targets: sequence from second token to end (shifted by 1)
    decoder_targets = padded_tam[:, 1:]
    
    # Vocab sizes (including index 0 for padding)
    eng_vocab_size = len(eng_tokenizer.word_index) + 1
    tam_vocab_size = len(tam_tokenizer.word_index) + 1
    
    return {
        "encoder_inputs": encoder_inputs,
        "decoder_inputs": decoder_inputs,
        "decoder_targets": decoder_targets,
        "max_eng_len": int(max_eng_len),
        "max_tam_len": int(max_tam_len),
        "eng_vocab_size": int(eng_vocab_size),
        "tam_vocab_size": int(tam_vocab_size)
    }


def split_data(
    encoder_inputs: np.ndarray,
    decoder_inputs: np.ndarray,
    decoder_targets: np.ndarray,
    test_size: float = TEST_SPLIT,
    random_state: int = RANDOM_STATE
):
    """Split dataset into training and testing sets."""
    return train_test_split(
        encoder_inputs,
        decoder_inputs,
        decoder_targets,
        test_size=test_size,
        random_state=random_state
    )


def save_preprocessor_artifacts(
    eng_tokenizer: Tokenizer,
    tam_tokenizer: Tokenizer,
    max_eng_len: int,
    max_tam_len: int,
    eng_vocab_size: int,
    tam_vocab_size: int,
    filepath: Optional[str] = None
) -> None:
    """Save tokenizers and metadata to disk."""
    path = filepath or TOKENIZERS_PATH
    metadata = {
        "eng_tokenizer": eng_tokenizer,
        "tam_tokenizer": tam_tokenizer,
        "max_eng_len": max_eng_len,
        "max_tam_len": max_tam_len,
        "eng_vocab_size": eng_vocab_size,
        "tam_vocab_size": tam_vocab_size,
        "eng_word_index": eng_tokenizer.word_index,
        "tam_word_index": tam_tokenizer.word_index,
        "tam_index_word": tam_tokenizer.index_word
    }
    with open(path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Preprocess artifacts successfully saved to {path}")


def load_preprocessor_artifacts(filepath: Optional[str] = None) -> Dict[str, Any]:
    """Load tokenizers and metadata from disk."""
    path = filepath or TOKENIZERS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer artifacts not found at: {path}")
    with open(path, "rb") as f:
        metadata = pickle.load(f)
    return metadata


if __name__ == "__main__":
    print("Testing Preprocessing Pipeline...")
    df = load_dataset()
    print(f"Loaded {len(df)} sentence pairs.")
    clean_df = preprocess_corpus(df)
    eng_tok, tam_tok = create_tokenizers(clean_df["english"].tolist(), clean_df["tamil"].tolist())
    processed = prepare_sequences(clean_df, eng_tok, tam_tok)
    print("Encoder Inputs shape:", processed["encoder_inputs"].shape)
    print("Decoder Inputs shape:", processed["decoder_inputs"].shape)
    print("Decoder Targets shape:", processed["decoder_targets"].shape)
    print("Max English Length:", processed["max_eng_len"])
    print("Max Tamil Length:", processed["max_tam_len"])
    print("English Vocab Size:", processed["eng_vocab_size"])
    print("Tamil Vocab Size:", processed["tam_vocab_size"])
    print("Preprocessing verification successful!")
