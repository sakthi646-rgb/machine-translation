"""
Training script for Machine Translation Using Encoder-Decoder Neural Network.
Trains a Seq2Seq LSTM model with Teacher Forcing, evaluates on test data,
generates training loss/accuracy graphs, and exports model artifacts.
"""

import os
import sys
import json
import argparse
from typing import Tuple, List, Dict, Any, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense, Dropout, Bidirectional, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from utils.config import (
    DATASET_PATH,
    MODEL_PATH,
    ENCODER_PATH,
    DECODER_PATH,
    TOKENIZERS_PATH,
    METRICS_PATH,
    PLOT_PATH,
    START_TOKEN,
    END_TOKEN,
    EMBEDDING_DIM,
    LSTM_UNITS,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    TEST_SPLIT,
    RANDOM_STATE,
    DROPOUT_RATE,
    PATIENCE
)
from preprocess import (
    load_dataset,
    preprocess_corpus,
    create_tokenizers,
    prepare_sequences,
    split_data,
    save_preprocessor_artifacts
)


@tf.keras.utils.register_keras_serializable(package="Custom")
def masked_loss(y_true, y_pred):
    """Mask zero-padding so loss is only calculated on actual tokens and <end>."""
    mask = tf.math.not_equal(y_true, 0)
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    mask = tf.cast(mask, dtype=loss.dtype)
    loss *= mask
    return tf.reduce_sum(loss) / tf.maximum(tf.reduce_sum(mask), 1.0)


@tf.keras.utils.register_keras_serializable(package="Custom")
def masked_acc(y_true, y_pred):
    """Mask zero-padding so accuracy is only calculated on actual tokens."""
    mask = tf.cast(tf.math.not_equal(y_true, 0), tf.float32)
    pred_classes = tf.cast(tf.argmax(y_pred, axis=-1), y_true.dtype)
    correct = tf.cast(tf.equal(y_true, pred_classes), tf.float32)
    return tf.reduce_sum(correct * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def build_seq2seq_model(
    eng_vocab_size: int,
    tam_vocab_size: int,
    max_eng_len: int,
    max_tam_len: int,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    learning_rate: float = LEARNING_RATE,
    dropout_rate: float = DROPOUT_RATE
):
    """
    Construct the Sequence-to-Sequence (Seq2Seq) model:
    - Encoder: Embedding -> Bidirectional LSTM -> Concatenated [state_h, state_c]
    - Decoder: Embedding -> LSTM (initialized with context) -> Dense Softmax
    - Also creates dedicated Encoder and Decoder inference models for step-by-step translation.
    """
    # ==========================
    # 1. ENCODER (TRAINING)
    # ==========================
    encoder_inputs = Input(shape=(max_eng_len,), name="encoder_inputs")
    enc_embedding_layer = Embedding(
        input_dim=eng_vocab_size,
        output_dim=embedding_dim,
        name="encoder_embedding"
    )
    enc_emb = enc_embedding_layer(encoder_inputs)
    if dropout_rate > 0:
        enc_emb = Dropout(dropout_rate, name="encoder_dropout")(enc_emb)
    
    encoder_bilstm = Bidirectional(
        LSTM(
            units=lstm_units // 2,
            dropout=dropout_rate,
            return_state=True,
            name="encoder_lstm"
        ),
        name="bidirectional_encoder"
    )
    _, forward_h, forward_c, backward_h, backward_c = encoder_bilstm(enc_emb)
    state_h = Concatenate(name="encoder_state_h")([forward_h, backward_h])
    state_c = Concatenate(name="encoder_state_c")([forward_c, backward_c])
    encoder_states = [state_h, state_c]

    # ==========================
    # 2. DECODER (TRAINING)
    # ==========================
    decoder_inputs = Input(shape=(max_tam_len - 1,), name="decoder_inputs")
    dec_embedding_layer = Embedding(
        input_dim=tam_vocab_size,
        output_dim=embedding_dim,
        name="decoder_embedding"
    )
    dec_emb = dec_embedding_layer(decoder_inputs)
    if dropout_rate > 0:
        dec_emb = Dropout(dropout_rate, name="decoder_dropout")(dec_emb)
    decoder_lstm = LSTM(
        units=lstm_units,
        dropout=dropout_rate,
        return_sequences=True,
        return_state=True,
        name="decoder_lstm"
    )
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
    decoder_dense = Dense(
        units=tam_vocab_size,
        activation="softmax",
        name="decoder_dense"
    )
    decoder_outputs = decoder_dense(decoder_outputs)

    # Full training model
    train_model = Model(
        inputs=[encoder_inputs, decoder_inputs],
        outputs=decoder_outputs,
        name="seq2seq_full_model"
    )
    optimizer = Adam(learning_rate=learning_rate)
    train_model.compile(
        optimizer=optimizer,
        loss=masked_loss,
        metrics=[masked_acc]
    )

    # ==========================
    # 3. INFERENCE MODELS
    # ==========================
    # Encoder Inference Model: Input sequence -> [state_h, state_c]
    encoder_model = Model(
        inputs=encoder_inputs,
        outputs=encoder_states,
        name="encoder_inference_model"
    )

    # Decoder Inference Model: Target token + Previous States -> Next Token Probabilities + New States
    dec_state_input_h = Input(shape=(lstm_units,), name="inf_dec_state_h")
    dec_state_input_c = Input(shape=(lstm_units,), name="inf_dec_state_c")
    dec_states_inputs = [dec_state_input_h, dec_state_input_c]

    dec_single_token_in = Input(shape=(1,), name="inf_dec_single_token_in")
    dec_single_emb = dec_embedding_layer(dec_single_token_in)
    
    dec_inf_out, inf_h, inf_c = decoder_lstm(
        dec_single_emb,
        initial_state=dec_states_inputs
    )
    dec_inf_states = [inf_h, inf_c]
    dec_inf_out = decoder_dense(dec_inf_out)

    decoder_model = Model(
        inputs=[dec_single_token_in] + dec_states_inputs,
        outputs=[dec_inf_out] + dec_inf_states,
        name="decoder_inference_model"
    )

    return train_model, encoder_model, decoder_model


def plot_and_save_history(history, save_path=PLOT_PATH):
    """Generate and save training vs validation loss and accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Loss plot
    axes[0].plot(history.history["loss"], label="Train Loss", color="#0077b6", linewidth=2)
    if "val_loss" in history.history:
        axes[0].plot(history.history["val_loss"], label="Val Loss", color="#f72585", linewidth=2, linestyle="--")
    axes[0].set_title("Model Loss per Epoch", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Accuracy plot
    acc_key = "accuracy" if "accuracy" in history.history else "masked_acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history.history else "val_masked_acc"
    axes[1].plot(history.history[acc_key], label="Train Accuracy", color="#2a9d8f", linewidth=2)
    if val_acc_key in history.history:
        axes[1].plot(history.history[val_acc_key], label="Val Accuracy", color="#e76f51", linewidth=2, linestyle="--")
    axes[1].set_title("Model Accuracy per Epoch", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Training curves saved to: {save_path}")


def decode_sequence_with_model(
    input_seq: np.ndarray,
    encoder_model: Model,
    decoder_model: Model,
    tam_word_index: dict,
    tam_index_word: dict,
    max_tam_len: int
) -> str:
    """Greedy inference decoding using encoder and decoder inference models."""
    states_value = encoder_model.predict(input_seq, verbose=0)
    
    # Initialize with <start> token
    target_seq = np.zeros((1, 1), dtype="int32")
    start_idx = tam_word_index.get(START_TOKEN, 1)
    target_seq[0, 0] = start_idx

    stop_condition = False
    decoded_sentence = []

    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
        sampled_token_index = int(np.argmax(output_tokens[0, -1, :]))
        sampled_word = tam_index_word.get(sampled_token_index, "")

        if sampled_word == END_TOKEN or len(decoded_sentence) >= max_tam_len or sampled_token_index == 0:
            stop_condition = True
        elif len(decoded_sentence) >= 2 and decoded_sentence[-1] == sampled_word and decoded_sentence[-2] == sampled_word:
            # Avoid getting stuck in repetitive token loops
            stop_condition = True
        else:
            decoded_sentence.append(sampled_word)
            target_seq[0, 0] = sampled_token_index
            states_value = [h, c]

    return " ".join(decoded_sentence).strip()


def calculate_test_bleu(
    X_test_enc: np.ndarray,
    Y_test_dec: np.ndarray,
    encoder_model: Model,
    decoder_model: Model,
    tam_word_index: dict,
    tam_index_word: dict,
    max_tam_len: int,
    eng_index_word: dict = None
) -> Tuple[float, list]:
    """Calculate corpus average BLEU score on the test set and display sample evaluations."""
    smoothing = SmoothingFunction().method1
    bleu_scores = []
    sample_evaluations = []

    print("\n--- Test Set Translation Samples ---")
    for i in range(len(X_test_enc)):
        input_seq = X_test_enc[i:i+1]
        pred_text = decode_sequence_with_model(
            input_seq, encoder_model, decoder_model, tam_word_index, tam_index_word, max_tam_len
        )
        
        # Build reference text from target sequence
        target_seq = Y_test_dec[i]
        ref_words = [tam_index_word.get(idx, "") for idx in target_seq if idx > 0 and tam_index_word.get(idx, "") != END_TOKEN]
        pred_words = pred_text.split()

        score = 0.0
        if ref_words:
            score = float(sentence_bleu([ref_words], pred_words, smoothing_function=smoothing))
            bleu_scores.append(score)

        eng_words = []
        if eng_index_word:
            eng_words = [eng_index_word.get(idx, "") for idx in input_seq[0] if idx > 0]
        eng_sent = " ".join(eng_words)
        ref_sent = " ".join(ref_words)

        if i < 8:
            try:
                print(f"[{i+1}] EN:   {eng_sent}")
                print(f"    REF:  {ref_sent}")
                print(f"    PRED: {pred_text}")
                print(f"    BLEU: {score:.4f}\n")
            except Exception:
                pass

        sample_evaluations.append({
            "english": eng_sent,
            "reference": ref_sent,
            "prediction": pred_text,
            "bleu": round(score, 4)
        })

    avg_bleu = float(np.mean(bleu_scores)) if bleu_scores else 0.0
    return avg_bleu, sample_evaluations


def train_pipeline(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    learning_rate: float = LEARNING_RATE,
    dropout_rate: float = DROPOUT_RATE,
    patience: int = PATIENCE
):
    """Complete end-to-end training pipeline."""
    print("=" * 60)
    print(" MACHINE TRANSLATION USING ENCODER-DECODER NEURAL NETWORK ")
    print(" English -> Tamil Seq2Seq with Bidirectional LSTM")
    print("=" * 60)

    # 1. Load Dataset
    print(f"\n[1/6] Loading dataset from: {DATASET_PATH}")
    df = load_dataset()
    print(f"Total sentence pairs loaded: {len(df)}")

    # 2. Preprocess
    print("\n[2/6] Cleaning text and preparing tokens...")
    clean_df = preprocess_corpus(df)
    eng_tok, tam_tok = create_tokenizers(
        clean_df["english"].tolist(),
        clean_df["tamil"].tolist()
    )
    seq_data = prepare_sequences(clean_df, eng_tok, tam_tok)
    
    max_eng_len = seq_data["max_eng_len"]
    max_tam_len = seq_data["max_tam_len"]
    eng_vocab_size = seq_data["eng_vocab_size"]
    tam_vocab_size = seq_data["tam_vocab_size"]

    print(f"English Vocabulary Size: {eng_vocab_size}")
    print(f"Tamil Vocabulary Size:   {tam_vocab_size}")
    print(f"Max English Sequence:    {max_eng_len} tokens")
    print(f"Max Tamil Sequence:      {max_tam_len} tokens")

    # 3. Save Preprocessor Artifacts
    save_preprocessor_artifacts(
        eng_tok, tam_tok, max_eng_len, max_tam_len, eng_vocab_size, tam_vocab_size
    )

    # 4. Split Data
    print(f"\n[3/6] Splitting dataset ({100 - int(TEST_SPLIT*100)}% Train / {int(TEST_SPLIT*100)}% Test)...")
    X_enc_tr, X_enc_ts, X_dec_tr, X_dec_ts, Y_dec_tr, Y_dec_ts = split_data(
        seq_data["encoder_inputs"],
        seq_data["decoder_inputs"],
        seq_data["decoder_targets"]
    )
    print(f"Training samples: {len(X_enc_tr)}, Test samples: {len(X_enc_ts)}")

    # 5. Build Models
    print("\n[4/6] Building Seq2Seq Encoder-Decoder BiLSTM Architecture...")
    train_model, encoder_model, decoder_model = build_seq2seq_model(
        eng_vocab_size=eng_vocab_size,
        tam_vocab_size=tam_vocab_size,
        max_eng_len=max_eng_len,
        max_tam_len=max_tam_len,
        embedding_dim=embedding_dim,
        lstm_units=lstm_units,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate
    )
    train_model.summary()

    # Callbacks for robust training and smooth convergence
    callbacks = [
        ReduceLROnPlateau(
            monitor="loss",
            factor=0.6,
            patience=5,
            min_lr=1e-4,
            verbose=1
        )
    ]

    # 6. Train Model
    print(f"\n[5/6] Training Model ({epochs} Epochs, Batch Size {batch_size})...")
    history = train_model.fit(
        [X_enc_tr, X_dec_tr],
        Y_dec_tr,
        validation_data=([X_enc_ts, X_dec_ts], Y_dec_ts),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # 7. Evaluate on Test Data
    print("\n[6/6] Evaluating model on test set...")
    eval_results = train_model.evaluate([X_enc_ts, X_dec_ts], Y_dec_ts, verbose=0)
    test_loss = float(eval_results[0])
    test_accuracy = float(eval_results[1])
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # BLEU score evaluation
    print("Computing Test BLEU score...")
    test_bleu, sample_evals = calculate_test_bleu(
        X_enc_ts,
        Y_dec_ts,
        encoder_model,
        decoder_model,
        tam_tok.word_index,
        tam_tok.index_word,
        max_tam_len,
        eng_tok.index_word
    )
    print(f"Test BLEU Score: {test_bleu:.4f}")

    # 8. Save Models and Metadata
    print(f"\nSaving full model to: {MODEL_PATH}")
    train_model.save(MODEL_PATH)
    print(f"Saving encoder model to: {ENCODER_PATH}")
    encoder_model.save(ENCODER_PATH)
    print(f"Saving decoder model to: {DECODER_PATH}")
    decoder_model.save(DECODER_PATH)

    # Save training curves plot
    plot_and_save_history(history, PLOT_PATH)

    # Save metrics JSON for dashboard
    actual_epochs_trained = len(history.history["loss"])
    train_acc_list = history.history.get("accuracy", history.history.get("masked_acc", [0.0]))
    val_acc_list = history.history.get("val_accuracy", history.history.get("val_masked_acc", [0.0]))
    metrics_data = {
        "final_train_loss": float(history.history["loss"][-1]),
        "final_train_accuracy": float(train_acc_list[-1]),
        "final_val_loss": float(history.history.get("val_loss", [0])[-1]),
        "final_val_accuracy": float(val_acc_list[-1]),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_bleu": test_bleu,
        "total_samples": len(df),
        "train_samples": len(X_enc_tr),
        "test_samples": len(X_enc_ts),
        "eng_vocab_size": eng_vocab_size,
        "tam_vocab_size": tam_vocab_size,
        "max_eng_len": max_eng_len,
        "max_tam_len": max_tam_len,
        "epochs": actual_epochs_trained,
        "embedding_dim": embedding_dim,
        "lstm_units": lstm_units,
        "dropout_rate": dropout_rate,
        "loss_history": [float(x) for x in history.history["loss"]],
        "val_loss_history": [float(x) for x in history.history.get("val_loss", [])],
        "accuracy_history": [float(x) for x in train_acc_list],
        "val_accuracy_history": [float(x) for x in val_acc_list],
        "sample_evaluations": sample_evals[:10]
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"Training metrics saved to: {METRICS_PATH}")

    print("\n" + "=" * 60)
    print(" TRAINING COMPLETED SUCCESSFULLY! ")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Tokenizers saved to: {TOKENIZERS_PATH}")
    print(f"Test BLEU: {test_bleu:.4f} (Validation Loss: {metrics_data['final_val_loss']:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train English-Tamil Seq2Seq LSTM Translation Model")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size for training")
    parser.add_argument("--embedding_dim", type=int, default=EMBEDDING_DIM, help="Embedding dimension")
    parser.add_argument("--lstm_units", type=int, default=LSTM_UNITS, help="LSTM hidden units")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate for Adam optimizer")
    parser.add_argument("--dropout", type=float, default=DROPOUT_RATE, help="Dropout rate for regularization")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="Early stopping patience")
    args = parser.parse_args()

    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        learning_rate=args.lr,
        dropout_rate=args.dropout,
        patience=args.patience
    )
