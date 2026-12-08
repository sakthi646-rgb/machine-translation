"""
Streamlit Web Application for Machine Translation Using Encoder-Decoder Neural Network.
Futuristic Dark Blue Glassmorphism UI for English-to-Tamil Neural Machine Translation.
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Ensure local modules can be imported
import sys
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from utils.config import (
    MODEL_PATH,
    ENCODER_PATH,
    DECODER_PATH,
    TOKENIZERS_PATH,
    METRICS_PATH,
    PLOT_PATH,
    DATASET_PATH,
    EMBEDDING_DIM,
    LSTM_UNITS
)
from translate import (
    is_model_ready,
    translate_sentence,
    evaluate_single_sentence
)
from preprocess import load_dataset

# Set Streamlit Page Config
st.set_page_config(
    page_title="AI Machine Translation | English to Tamil",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Futuristic Dark Blue Theme CSS with Glassmorphism
CUSTOM_CSS = """
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Noto+Sans+Tamil:wght@400;600;700&display=swap');

    :root {
        --bg-main: #0a0f24;
        --bg-card: rgba(16, 27, 61, 0.7);
        --bg-card-hover: rgba(22, 38, 86, 0.85);
        --border-glass: rgba(72, 202, 228, 0.25);
        --border-glow: rgba(0, 180, 216, 0.5);
        --text-primary: #f0f4f8;
        --text-secondary: #94a3b8;
        --accent-cyan: #48cae4;
        --accent-blue: #0077b6;
        --accent-gradient: linear-gradient(135deg, #0077b6 0%, #00b4d8 50%, #90e0ef 100%);
        --tamil-font: 'Noto Sans Tamil', 'Inter', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 10% 20%, #060b1e 0%, #0b132b 50%, #080d21 100%);
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }

    /* Glass Container */
    .glass-card {
        background: var(--bg-card);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--border-glass);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }

    .glass-card:hover {
        border-color: var(--border-glow);
        box-shadow: 0 12px 40px 0 rgba(0, 180, 216, 0.2);
    }

    /* Header Banner */
    .hero-container {
        text-align: center;
        padding: 30px 20px 20px 20px;
        margin-bottom: 24px;
        background: linear-gradient(180deg, rgba(16, 27, 61, 0.8) 0%, rgba(10, 15, 36, 0.4) 100%);
        border-radius: 20px;
        border: 1px solid var(--border-glass);
    }

    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #caf0f8 0%, #48cae4 50%, #0077b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        font-size: 1.25rem;
        color: #90e0ef;
        font-weight: 500;
        margin-bottom: 16px;
    }

    /* Badges */
    .badge-container {
        display: flex;
        justify-content: center;
        gap: 12px;
        flex-wrap: wrap;
        margin-top: 10px;
    }

    .meta-badge {
        background: rgba(0, 119, 182, 0.25);
        border: 1px solid rgba(72, 202, 228, 0.4);
        color: #caf0f8;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.3px;
    }

    /* Output Box */
    .translation-output-box {
        background: rgba(13, 21, 48, 0.85);
        border: 1.5px solid #00b4d8;
        border-radius: 14px;
        padding: 22px;
        min-height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: inset 0 0 15px rgba(0, 180, 216, 0.15);
    }

    .tamil-output-text {
        font-family: var(--tamil-font);
        font-size: 1.8rem;
        font-weight: 600;
        color: #48cae4;
        line-height: 1.5;
        letter-spacing: 0.5px;
    }

    .output-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
        font-weight: 600;
    }

    /* Action Buttons */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0077b6 0%, #00b4d8 100%);
        color: #ffffff;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 12px;
        padding: 10px 24px;
        box-shadow: 0 4px 15px rgba(0, 119, 182, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }

    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #0096c7 0%, #48cae4 100%);
        color: #03045e;
        box-shadow: 0 6px 22px rgba(72, 202, 228, 0.6);
        transform: translateY(-2px);
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background: rgba(16, 27, 61, 0.6);
        border: 1px solid rgba(72, 202, 228, 0.2);
        padding: 14px 18px;
        border-radius: 12px;
        backdrop-filter: blur(8px);
    }

    [data-testid="stMetricLabel"] {
        color: #90e0ef !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #080d21;
        border-right: 1px solid rgba(72, 202, 228, 0.15);
    }

    /* History table */
    .history-item {
        background: rgba(22, 34, 70, 0.6);
        border-left: 3px solid #00b4d8;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 6px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Initialize Session State
if "history" not in st.session_state:
    st.session_state["history"] = []
if "input_text" not in st.session_state:
    st.session_state["input_text"] = "How are you"


# Helper Functions
def load_metrics():
    """Load cached metrics from json."""
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# Sidebar Navigation & Information
with st.sidebar:
    st.markdown("### ⚙️ System Control")
    
    # Model Status Badge
    model_available = is_model_ready()
    if model_available:
        st.success("🟢 Model Status: **Online & Ready**")
    else:
        st.error("🔴 Model Status: **Not Trained / Missing**")
        st.info("Run `python train.py` to train and generate model artifacts.")

    st.markdown("---")
    st.markdown("### 📊 Architecture Overview")
    st.markdown(
        """
        - **Model:** Sequence-to-Sequence (Seq2Seq)
        - **Encoder:** Embedding + LSTM (`256` units)
        - **Decoder:** Embedding + LSTM (`256` units) + Dense Softmax
        - **Training Technique:** Teacher Forcing
        - **Loss:** Sparse Categorical Crossentropy
        - **Language Pair:** English (en) ➔ Tamil (ta)
        """
    )
    
    st.markdown("---")
    st.markdown("### 💡 Quick Sample Prompts")
    sample_queries = [
        "How are you",
        "What is your name",
        "I like python",
        "Hello",
        "I am a student",
        "Thank you very much",
        "Where is the bus stop",
        "It is raining today",
        "Machine learning is interesting",
        "Knowledge is power"
    ]
    
    selected_sample = st.selectbox("Choose a sample sentence:", ["-- Select --"] + sample_queries)
    if selected_sample != "-- Select --":
        st.session_state["input_text"] = selected_sample

    st.markdown("---")
    if st.button("🗑️ Clear Translation History"):
        st.session_state["history"] = []
        st.rerun()


# Main Application Layout
# Hero Header
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">🌐 AI Machine Translation</div>
        <div class="hero-subtitle">English → Tamil Neural Machine Translation</div>
        <div class="badge-container">
            <span class="meta-badge">🧠 Model: Encoder–Decoder LSTM</span>
            <span class="meta-badge">🔄 Pair: English → Tamil</span>
            <span class="meta-badge">⚡ Architecture: Seq2Seq Neural Network</span>
            <span class="meta-badge">🎯 Inference: Greedy Autoregressive</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Tabs Navigation
tab_translate, tab_dashboard, tab_eval, tab_dataset = st.tabs([
    "🔤 Neural Translator",
    "📈 Model Dashboard",
    "🧪 Model Evaluation",
    "📚 Dataset Explorer"
])


# ==============================================================================
# TAB 1: NEURAL TRANSLATOR
# ==============================================================================
with tab_translate:
    if not model_available:
        st.warning(
            """
            ⚠️ **Translation Model Artifacts Not Found!**
            
            The Seq2Seq model has not been trained yet. To generate the model and vocabulary artifacts, run:
            ```bash
            python train.py
            ```
            Once training completes, refresh this page to start translating!
            """
        )
    else:
        col_in, col_out = st.columns([1, 1], gap="medium")

        with col_in:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="output-label">Input English Sentence</div>', unsafe_allow_html=True)
            
            user_input = st.text_area(
                label="English Input",
                value=st.session_state.get("input_text", ""),
                height=140,
                placeholder="Type or paste an English sentence here (e.g., 'How are you?')...",
                label_visibility="collapsed"
            )

            btn_col1, btn_col2 = st.columns([2, 1])
            with btn_col1:
                translate_btn = st.button("🔄 Translate to Tamil", key="translate_button")
            with btn_col2:
                clear_btn = st.button("Clear Input", key="clear_input_button")
                if clear_btn:
                    st.session_state["input_text"] = ""
                    st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

        with col_out:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="output-label">Tamil Translation Output</div>', unsafe_allow_html=True)
            
            output_container = st.empty()
            info_container = st.empty()

            # Execute translation on button click or default run
            if translate_btn or (user_input and len(st.session_state["history"]) == 0):
                if not user_input.strip():
                    output_container.markdown(
                        """
                        <div class="translation-output-box">
                            <span style="color: #94a3b8; font-style: italic;">Please enter an English sentence to translate.</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    start_time = time.time()
                    with st.spinner("🧠 Translating sequence through LSTM Encoder–Decoder..."):
                        try:
                            result = translate_sentence(user_input)
                            elapsed = time.time() - start_time
                            tamil_text = result["translated_text"]

                            if tamil_text:
                                output_container.markdown(
                                    f"""
                                    <div class="translation-output-box">
                                        <div class="tamil-output-text">{tamil_text}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )

                                # Record history
                                st.session_state["history"].insert(0, {
                                    "time": datetime.now().strftime("%H:%M:%S"),
                                    "english": user_input,
                                    "tamil": tamil_text,
                                    "latency": f"{elapsed:.3f}s"
                                })

                                if result["unknown_words"]:
                                    info_container.info(f"ℹ️ Out-of-vocabulary words handled: {', '.join(result['unknown_words'])}")
                            else:
                                output_container.warning("No translation produced. Try phrasing with common words.")
                        except Exception as e:
                            output_container.error(f"Translation error: {str(e)}")
            else:
                # Show last translation or placeholder
                if st.session_state["history"]:
                    last_item = st.session_state["history"][0]
                    output_container.markdown(
                        f"""
                        <div class="translation-output-box">
                            <div class="tamil-output-text">{last_item['tamil']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    output_container.markdown(
                        """
                        <div class="translation-output-box">
                            <span style="color: #64748b; font-style: italic;">Generated Tamil translation will appear here...</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.markdown('</div>', unsafe_allow_html=True)

        # Translation History Section
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📜 Translation History")
        if st.session_state["history"]:
            history_df = pd.DataFrame(st.session_state["history"])
            history_df.columns = ["Timestamp", "English Input", "Tamil Translation", "Latency"]
            st.dataframe(history_df, use_container_width=True)
        else:
            st.write("No translation queries logged yet in this session.")
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# TAB 2: MODEL DASHBOARD
# ==============================================================================
with tab_dashboard:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📊 Seq2Seq Neural Architecture Metrics")
    
    metrics = load_metrics()
    
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric(
            label="Total Dataset Samples",
            value=metrics["total_samples"] if metrics else "91"
        )
    with m_col2:
        st.metric(
            label="English Vocab Size",
            value=metrics["eng_vocab_size"] if metrics else "165"
        )
    with m_col3:
        st.metric(
            label="Tamil Vocab Size",
            value=metrics["tam_vocab_size"] if metrics else "183"
        )
    with m_col4:
        st.metric(
            label="Max Sequence Length",
            value=f"{metrics.get('max_eng_len', 8)} (En) / {metrics.get('max_tam_len', 7)} (Ta)" if metrics else "8 / 7"
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # Architecture Details & Training Curves
    col_arch, col_curves = st.columns([1, 1], gap="medium")
    
    with col_arch:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧠 Model Hyperparameters")
        st.markdown(
            f"""
            - **Embedding Dimension:** `{EMBEDDING_DIM}`
            - **Encoder LSTM Units:** `{LSTM_UNITS}`
            - **Decoder LSTM Units:** `{LSTM_UNITS}`
            - **Decoder Output:** Dense Softmax over `{metrics.get('tam_vocab_size', 183) if metrics else 183}` classes
            - **Optimizer:** Adam (learning_rate=0.002)
            - **Objective Function:** `sparse_categorical_crossentropy`
            - **Decoding Strategy:** Greedy Autoregressive Decoding with `<start>` and `<end>` boundary tokens
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_curves:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📉 Training Curves")
        if PLOT_PATH.exists():
            st.image(str(PLOT_PATH), use_container_width=True, caption="Model Loss & Accuracy over Epochs")
        elif metrics and "loss_history" in metrics:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(metrics["loss_history"], label="Loss", color="#0077b6")
            ax.plot(metrics["accuracy_history"], label="Accuracy", color="#2a9d8f")
            ax.legend()
            st.pyplot(fig)
        else:
            st.info("Training plot will appear once `train.py` completes.")
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# TAB 3: MODEL EVALUATION
# ==============================================================================
with tab_eval:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🧪 Test Set Performance & BLEU Metrics")
    
    metrics = load_metrics()
    
    e_col1, e_col2, e_col3, e_col4 = st.columns(4)
    with e_col1:
        st.metric(
            label="Training Loss",
            value=f"{metrics.get('final_train_loss', 0.0):.4f}" if metrics else "N/A"
        )
    with e_col2:
        st.metric(
            label="Training Accuracy",
            value=f"{metrics.get('final_train_accuracy', 0.0)*100:.1f}%" if metrics else "N/A"
        )
    with e_col3:
        st.metric(
            label="Test Loss",
            value=f"{metrics.get('test_loss', 0.0):.4f}" if metrics else "N/A"
        )
    with e_col4:
        st.metric(
            label="Corpus BLEU Score",
            value=f"{metrics.get('test_bleu', 0.0):.4f}" if metrics else "N/A"
        )
    
    st.markdown('</div>', unsafe_allow_html=True)

    # Interactive Test Sentence Evaluation
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🔍 Interactive Evaluation on Sample Sentences")
    st.write("Test model inference against known ground truth translations and inspect sentence-level BLEU scores:")
    
    test_suite = [
        ("how are you", "நீங்கள் எப்படி இருக்கிறீர்கள்"),
        ("what is your name", "உங்கள் பெயர் என்ன"),
        ("i am a student", "நான் ஒரு மாணவன்"),
        ("i like python", "எனக்கு பைதான் பிடிக்கும்"),
        ("thank you very much", "மிக்க நன்றி"),
        ("this is a school", "இது ஒரு பள்ளி"),
        ("knowledge is power", "அறிவே ஆற்றல்"),
        ("it is raining today", "இன்று மழை பெய்கிறது"),
    ]

    eval_results = []
    if model_available:
        for en, ta_ref in test_suite:
            res = evaluate_single_sentence(en, ta_ref)
            eval_results.append({
                "English Input": res["english"],
                "Reference Tamil": res["reference"],
                "Model Prediction": res["prediction"],
                "Sentence BLEU": res["bleu_score"]
            })
        
        eval_df = pd.DataFrame(eval_results)
        st.dataframe(eval_df, use_container_width=True)
    else:
        st.info("Model must be trained to run interactive evaluation suite.")

    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# TAB 4: DATASET EXPLORER
# ==============================================================================
with tab_dataset:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📚 Parallel Corpus Explorer")
    try:
        raw_df = load_dataset()
        st.write(f"Displaying **{len(raw_df)}** parallel English–Tamil sentence pairs across 10 conversational categories:")
        
        search_kw = st.text_input("Filter dataset by keyword:", "")
        if search_kw.strip():
            filtered = raw_df[
                raw_df["english"].str.contains(search_kw, case=False, na=False) |
                raw_df["tamil"].str.contains(search_kw, case=False, na=False)
            ]
            st.dataframe(filtered, use_container_width=True)
        else:
            st.dataframe(raw_df, use_container_width=True)
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
    st.markdown('</div>', unsafe_allow_html=True)
