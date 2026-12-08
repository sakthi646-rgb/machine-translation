"""
Inference module for Machine Translation Using Encoder-Decoder Neural Network.
Loads trained models and tokenizers to translate English sentences to Tamil.
"""

import sys
import re
from typing import Tuple, Optional, Dict, Any
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from utils.config import (
    MODEL_PATH,
    ENCODER_PATH,
    DECODER_PATH,
    TOKENIZERS_PATH,
    START_TOKEN,
    END_TOKEN,
    MAX_GEN_LEN
)
from preprocess import clean_english, load_preprocessor_artifacts

# In-memory cached artifacts
_ENCODER_MODEL = None
_DECODER_MODEL = None
_METADATA = None

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def is_model_ready() -> bool:
    """Check if model and tokenizer artifacts exist on disk."""
    return ENCODER_PATH.exists() and DECODER_PATH.exists() and TOKENIZERS_PATH.exists()


def load_inference_artifacts(force_reload: bool = False) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load encoder model, decoder model, and tokenizers.
    Caches artifacts in memory for fast repeated translations.
    """
    global _ENCODER_MODEL, _DECODER_MODEL, _METADATA

    if not is_model_ready():
        raise FileNotFoundError(
            f"Model artifacts not found! Please run 'python train.py' first to train the Seq2Seq model.\n"
            f"Expected paths:\n- {ENCODER_PATH}\n- {DECODER_PATH}\n- {TOKENIZERS_PATH}"
        )

    if _ENCODER_MODEL is None or _DECODER_MODEL is None or _METADATA is None or force_reload:
        print("Loading translation models and tokenizers into memory...")
        _ENCODER_MODEL = tf.keras.models.load_model(ENCODER_PATH)
        _DECODER_MODEL = tf.keras.models.load_model(DECODER_PATH)
        _METADATA = load_preprocessor_artifacts(TOKENIZERS_PATH)

    return _ENCODER_MODEL, _DECODER_MODEL, _METADATA


def translate_sentence(
    sentence: str,
    max_gen_length: int = MAX_GEN_LEN
) -> Dict[str, Any]:
    """
    Translate an English input sentence to Tamil using the trained Seq2Seq model.
    
    Parameters:
        sentence: English input sentence string.
        max_gen_length: maximum tokens to generate before stopping.
        
    Returns:
        Dictionary with:
        - input_text: cleaned input string
        - translated_text: generated Tamil translation string
        - tokens: list of generated Tamil words
        - unknown_words: list of words in input not found in English vocabulary
    """
    if not sentence or not sentence.strip():
        return {
            "input_text": "",
            "translated_text": "",
            "tokens": [],
            "unknown_words": []
        }

    encoder_model, decoder_model, meta = load_inference_artifacts()
    
    eng_tokenizer = meta["eng_tokenizer"]
    tam_tokenizer = meta["tam_tokenizer"]
    max_eng_len = meta["max_eng_len"]
    max_tam_len = min(meta["max_tam_len"] + 5, max_gen_length)
    tam_index_word = meta["tam_index_word"]
    tam_word_index = meta["tam_word_index"]
    eng_word_index = meta["eng_word_index"]

    # 1. Clean and tokenize input English sentence
    cleaned_input = clean_english(sentence)
    if not cleaned_input:
        return {
            "input_text": sentence,
            "translated_text": "",
            "tokens": [],
            "unknown_words": []
        }

    input_words = cleaned_input.split()
    unknown_words = [w for w in input_words if w not in eng_word_index]

    # Convert to sequence and pad
    seq = eng_tokenizer.texts_to_sequences([cleaned_input])
    padded_input = pad_sequences(seq, maxlen=max_eng_len, padding="post")

    # 2. Pass input sequence through encoder
    # Returns [state_h, state_c]
    states_value = encoder_model.predict(padded_input, verbose=0)

    # 3. Initialize decoder with <start> token
    target_seq = np.zeros((1, 1), dtype="int32")
    start_idx = tam_word_index.get(START_TOKEN, 1)
    target_seq[0, 0] = start_idx

    # 4. Generate Tamil words one-by-one
    decoded_words = []
    stop_condition = False

    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
        sampled_token_index = int(np.argmax(output_tokens[0, -1, :]))
        sampled_word = tam_index_word.get(sampled_token_index, "")

        # 5. Stop when <end> token is produced or maximum length is reached
        if (
            sampled_word == END_TOKEN
            or len(decoded_words) >= max_tam_len
            or sampled_token_index == 0
        ):
            stop_condition = True
        elif len(decoded_words) >= 2 and decoded_words[-1] == sampled_word and decoded_words[-2] == sampled_word:
            # Prevent degenerate repetition loops
            stop_condition = True
        else:
            if sampled_word:
                decoded_words.append(sampled_word)
            target_seq[0, 0] = sampled_token_index
            states_value = [h, c]

    final_tamil_sentence = " ".join(decoded_words).strip()
    return {
        "input_text": cleaned_input,
        "translated_text": final_tamil_sentence,
        "tokens": decoded_words,
        "unknown_words": unknown_words
    }


def evaluate_single_sentence(
    english_sentence: str,
    reference_tamil: str
) -> Dict[str, Any]:
    """Translate and calculate sentence BLEU score against a reference translation."""
    result = translate_sentence(english_sentence)
    pred_words = result["tokens"]
    
    # Clean reference
    ref_cleaned = re.sub(r"[^\u0B80-\u0BFFa-zA-Z0-9\s]", " ", reference_tamil)
    ref_words = ref_cleaned.strip().split()
    
    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu([ref_words], pred_words, smoothing_function=smoothing) if ref_words else 0.0

    return {
        "english": english_sentence,
        "reference": " ".join(ref_words),
        "prediction": result["translated_text"],
        "bleu_score": round(float(bleu), 4)
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_query = " ".join(sys.argv[1:])
    else:
        test_query = "How are you"

    print(f"Translating: '{test_query}'")
    if not is_model_ready():
        print("Error: Trained model not found. Please train the model first by running:\n  python train.py")
        sys.exit(1)

    res = translate_sentence(test_query)
    print(f"Input:       {res['input_text']}")
    print(f"Translation: {res['translated_text']}")
    if res["unknown_words"]:
        print(f"Note: Unrecognized words: {res['unknown_words']}")
