import re
from pathlib import Path

import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# -------------------- Page configuration --------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


# -------------------- Custom CSS --------------------
st.markdown(
    """
    <style>
    /* Main page background and Streamlit top header */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #101827 0%, #172554 55%, #312e81 100%);
        color: #f8fafc;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        display: none !important;
    }

    .main .block-container {
        max-width: 850px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    /* Keep normal text readable on the dark background */
    .stApp, .stApp p, .stApp label, .stApp [data-testid="stMarkdownContainer"] {
        color: #f8fafc;
    }

    /* Text area: white input surface with dark readable text */
    [data-testid="stTextArea"] textarea {
        background-color: #ffffff !important;
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
        caret-color: #172033 !important;
    }

    [data-testid="stTextArea"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }

    [data-testid="stTextArea"] label,
    [data-testid="stTextArea"] label p {
        color: #ffffff !important;
    }

    .movie-card {
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 22px;
        padding: 28px;
        margin: 12px 0 22px 0;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
    }

    .hero-title {
        text-align: center;
        color: #ffffff;
        font-size: 2.35rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        text-align: center;
        color: #cbd5e1;
        font-size: 1rem;
        margin-bottom: 1.8rem;
    }

    .result-positive {
        background: rgba(22, 163, 74, 0.17);
        border: 1px solid rgba(74, 222, 128, 0.55);
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        color: #bbf7d0;
        font-size: 1.35rem;
        font-weight: 750;
    }

    .result-negative {
        background: rgba(220, 38, 38, 0.17);
        border: 1px solid rgba(248, 113, 113, 0.55);
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        color: #fecaca;
        font-size: 1.35rem;
        font-weight: 750;
    }

    div.stButton > button {
        width: 100%;
        border: 0;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        color: white;
        font-weight: 700;
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        transition: 0.2s ease-in-out;
    }

    div.stButton > button:hover {
        border: 0;
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.35);
        color: white;
    }

    .small-note {
        color: #cbd5e1;
        font-size: 0.86rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# -------------------- Load model and NLP resources --------------------
MODEL_PATH = Path(__file__).parent / "movie_sentiment_model.pkl"


@st.cache_resource
def load_nltk_resources():
    """Download and load the NLTK resources needed by preprocessing."""
    for resource, package in [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)

    return set(stopwords.words("english")), WordNetLemmatizer()


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Keep the pickle file in the same folder as app.py."
        )

    artifacts = joblib.load(MODEL_PATH)

    if not isinstance(artifacts, dict) or "model" not in artifacts or "bow" not in artifacts:
        raise ValueError(
            "The pickle file must contain a dictionary with 'model' and 'bow' keys."
        )

    return artifacts["model"], artifacts["bow"]


def preprocess_text(review, stop_words, lemmatizer):
    """
    Match the preprocessing used during model training:
    lowercase -> remove special characters -> split -> remove stopwords
    -> lemmatize.
    """
    text = str(review).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)


# -------------------- App interface --------------------
st.markdown(
    '<div class="hero-title">🎬 Movie Review Sentiment Analysis</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-subtitle">'
    'Enter a movie review to predict whether its sentiment is positive or negative.'
    '</div>',
    unsafe_allow_html=True
)

try:
    stop_words, lemmatizer = load_nltk_resources()
    model, bow = load_artifacts()
except Exception as error:
    st.error(f"Unable to load the model or NLP resources: {error}")
    st.info(
        "Check that movie_sentiment_model.pkl is in the same folder as app.py "
        "and install the packages listed in requirements.txt."
    )
    st.stop()

st.markdown('<div class="movie-card">', unsafe_allow_html=True)

review = st.text_area(
    "Enter your movie review",
    placeholder="Example: The movie was wonderful, the acting was brilliant and I really enjoyed it...",
    height=170
)

analyze = st.button("Analyze Sentiment", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

if analyze:
    if not review.strip():
        st.warning("Please enter a movie review first.")
    else:
        cleaned_review = preprocess_text(review, stop_words, lemmatizer)

        if not cleaned_review.strip():
            st.warning(
                "The review contains no usable words after preprocessing. "
                "Please enter a longer review."
            )
        else:
            review_vector = bow.transform([cleaned_review])
            prediction = str(model.predict(review_vector)[0]).strip().lower()

            if prediction == "positive":
                st.markdown(
                    '<div class="result-positive">😊 Positive Movie Review</div>',
                    unsafe_allow_html=True
                )
            elif prediction == "negative":
                st.markdown(
                    '<div class="result-negative">☹️ Negative Movie Review</div>',
                    unsafe_allow_html=True
                )
            else:
                st.success(f"Predicted sentiment: {prediction.title()}")

