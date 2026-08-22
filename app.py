import streamlit as st
import pickle
import string
import os
import logging
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ========== Setup Logging ==========
logging.basicConfig(level=logging.INFO)

# ========== Page Configuration ==========
st.set_page_config(
    page_title="SMS & Email Spam Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== Custom CSS Styling ==========
st.markdown("""
<style>
    /* Main layout & background styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FF4B4B 0%, #FF8F8F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    
    /* Result Banners */
    .spam-box {
        background: rgba(255, 75, 75, 0.1);
        border-left: 6px solid #FF4B4B;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1.5rem;
    }
    .ham-box {
        background: rgba(40, 167, 69, 0.1);
        border-left: 6px solid #28a745;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1.5rem;
    }
    
    /* Metric Card Styling */
    .stat-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    /* Sidebar Styling */
    .sidebar-header {
        font-weight: 700;
        font-size: 1.2rem;
        color: #31333F;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ========== NLTK Data Setup ==========
@st.cache_resource
def load_nltk_resources():
    resources = ['tokenizers/punkt', 'tokenizers/punkt_tab', 'corpora/stopwords']
    for res in resources:
        try:
            nltk.data.find(res)
        except LookupError:
            pkg_name = res.split('/')[-1]
            nltk.download(pkg_name, quiet=True)

load_nltk_resources()
ps = PorterStemmer()

# ========== Text Transformation Function ==========
def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    
    # Keep only alphanumeric tokens
    tokens = [i for i in tokens if i.isalnum()]
    
    # Remove stopwords and punctuation
    stop_words = set(stopwords.words('english'))
    tokens = [i for i in tokens if i not in stop_words and i not in string.punctuation]
    
    # Apply Porter Stemming
    tokens = [ps.stem(i) for i in tokens]
    
    return " ".join(tokens)

# ========== Model & Vectorizer Loader ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECT_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')

@st.cache_resource
def load_artifacts():
    try:
        with open(VECT_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        return vectorizer, model
    except Exception as e:
        logging.exception(f"Error loading model/vectorizer: {e}")
        return None, None

tfidf, model = load_artifacts()

if tfidf is None or model is None:
    st.error("⚠️ Failed to load machine learning models. Please check repository model files.")
    st.stop()

# ========== Session State Initialization ==========
if 'user_input' not in st.session_state:
    st.session_state['user_input'] = ""

# ========== Sidebar Section ==========
with st.sidebar:
    st.markdown('<p class="sidebar-header">🛡️ App Navigation & Info</p>', unsafe_allow_html=True)
    st.info("""
    **SMS & Email Spam Classifier**
    
    This application uses Natural Language Processing (NLP) and a **Stacking Ensemble Classifier** to detect malicious or spam messages with high precision.
    """)
    
    st.markdown("---")
    st.markdown("### 🧪 Quick Test Samples")
    st.caption("Click a sample to populate the message area:")
    
    sample_spam_1 = "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Call 09061701461. Claim code KL341. Valid 12 hours."
    sample_spam_2 = "URGENT! Your Mobile number has been awarded a £2000 bonus cash prize! Call 09058094565 now to claim."
    sample_ham_1 = "Hey, are we still meeting for lunch today at 12:30 PM? Let me know if you need me to bring anything."
    sample_ham_2 = "Hey mate, I've uploaded the project report files to Google Drive. Check them out when you get a chance."
    
    if st.button("🚨 Sample Spam 1"):
        st.session_state['user_input'] = sample_spam_1
    if st.button("🚨 Sample Spam 2"):
        st.session_state['user_input'] = sample_spam_2
    if st.button("✅ Sample Ham 1"):
        st.session_state['user_input'] = sample_ham_1
    if st.button("✅ Sample Ham 2"):
        st.session_state['user_input'] = sample_ham_2

    st.markdown("---")
    st.markdown("### ⚙️ Technical Specs")
    st.markdown("""
    - **Vectorization:** TF-IDF Vectorizer
    - **Ensemble Model:** Stacking Classifier
    - **Base Models:** Naive Bayes, SVC, Extra Trees, Random Forest
    - **Dataset:** SMS Spam Collection
    """)

# ========== Main Application Layout ==========
st.markdown('<h1 class="main-title">SMS & Email Spam Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Instantly analyze text messages or emails to protect against unwanted spam and phishing.</p>', unsafe_allow_html=True)

col_input, col_stats = st.columns([2, 1])

with col_input:
    input_text = st.text_area(
        "Enter Message or Email Content:",
        value=st.session_state['user_input'],
        height=180,
        placeholder="Paste your message here (e.g., 'Congratulations! You won a gift card...')"
    )

with col_stats:
    st.markdown("#### Message Metrics")
    char_count = len(input_text)
    word_count = len(input_text.split()) if input_text.strip() else 0
    
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.metric("Characters", char_count)
    with m_col2:
        st.metric("Words", word_count)
        
    st.caption("Preprocessing converts text to lowercase, removes punctuation & stopwords, and applies Porter Stemming.")

btn_col1, btn_col2, _ = st.columns([1, 1, 3])

with btn_col1:
    predict_btn = st.button("🔍 Classify Message", type="primary", use_container_width=True)

with btn_col2:
    if st.button("🗑️ Clear Text", use_container_width=True):
        st.session_state['user_input'] = ""
        st.rerun()

# ========== Prediction Logic & Output ==========
if predict_btn:
    if not input_text.strip():
        st.warning("⚠️ Please enter or select a message before classifying.")
    else:
        with st.spinner("Analyzing message with NLP pipeline..."):
            try:
                # 1. Text Preprocessing
                transformed = transform_text(input_text)
                
                # 2. Vectorization
                vector_input = tfidf.transform([transformed]).toarray()
                
                # 3. Prediction & Probability Calculation
                prediction = model.predict(vector_input)[0]
                
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(vector_input)[0]
                    spam_confidence = probs[1] * 100
                    ham_confidence = probs[0] * 100
                else:
                    spam_confidence = 100.0 if prediction == 1 else 0.0
                    ham_confidence = 100.0 - spam_confidence

                st.markdown("---")
                st.subheader("Analysis Result")
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class="spam-box">
                        <h2 style="color: #FF4B4B; margin: 0;">🚨 SPAM DETECTED</h2>
                        <p style="font-size: 1.1rem; margin-top: 0.5rem; color: #721c24;">
                            This message displays characteristic patterns of unwanted spam or phishing content.
                        </p>
                        <h4>Confidence Score: <b>{spam_confidence:.1f}%</b></h4>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(spam_confidence / 100.0)
                    st.error("💡 **Recommendation:** Exercise caution. Do not click links, open attachments, or reply with personal details.")
                else:
                    st.markdown(f"""
                    <div class="ham-box">
                        <h2 style="color: #28a745; margin: 0;">✅ LEGITIMATE (NOT SPAM)</h2>
                        <p style="font-size: 1.1rem; margin-top: 0.5rem; color: #155724;">
                            This message appears clean and safe based on standard communication metrics.
                        </p>
                        <h4>Confidence Score: <b>{ham_confidence:.1f}%</b></h4>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(ham_confidence / 100.0)
                    st.success("💡 **Recommendation:** This message is classified as safe ham. No security flags raised.")
                    
            except Exception as e:
                logging.exception("Prediction failed")
                st.error(f"❌ An error occurred during classification: {e}")

# Footer
st.markdown("---")
st.caption("Developed with Python, Scikit-Learn & Streamlit | SMS Spam Detection Model")
