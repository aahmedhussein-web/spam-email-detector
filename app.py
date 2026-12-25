import re
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 760px; padding-top: 2rem;}
.hero {text-align: center; padding: 1rem 0 0.5rem;}
.hero h1 {font-size: 2.5rem; margin-bottom: 0.2rem;}
.hero p {color: #8a8f98; font-size: 1.05rem;}
.result {border-radius: 16px; padding: 1.3rem 1.6rem; margin: 0.8rem 0; border: 1px solid;}
.result.spam {background: rgba(239,68,68,.12); border-color: rgba(239,68,68,.5);}
.result.ham {background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.5);}
.result h3 {margin: 0.2rem 0 0.2rem 0;}
.result small {color: #8a8f98;}
.model-name {font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: #8a8f98;}
.bar {height: 10px; border-radius: 6px; background: rgba(128,128,128,.25); margin-top: .8rem; overflow: hidden;}
.bar > div {height: 100%; border-radius: 6px;}
div.stButton > button {border-radius: 10px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

SPAM_EX = ("Subject: You have won $1,000,000!!!\n\nCongratulations! You were selected as our "
           "lucky winner. Click here now to claim your free prize. Limited time offer, act now!")
HAM_EX = ("Subject: meeting tomorrow\n\nHi team, the project meeting is moved to 3 pm tomorrow. "
          "Please send me the updated report before then. Thanks.")
PHISH_EX = ("Subject: your account\n\nDear customer, we noticed a problem with your account. "
            "Please confirm your details to avoid suspension.")


@st.cache_resource
def load():
    models = {
        "Logistic Regression": joblib.load("spam_model.pkl"),
        "Naive Bayes": joblib.load("spam_model_nb.pkl"),
    }
    return models, joblib.load("tfidf_vectorizer.pkl")


models, vec = load()


def clean(t):
    t = t.lower()
    t = re.sub(r"^subject:", " ", t)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def set_example(text):
    st.session_state.email = text


def show_result(name, prob):
    is_spam = prob >= 0.5
    cls = "spam" if is_spam else "ham"
    color = "#ef4444" if is_spam else "#22c55e"
    title = "🚨 SPAM" if is_spam else "✅ NOT SPAM"
    conf = prob if is_spam else 1 - prob
    st.markdown(f"""
    <div class="result {cls}">
        <div class="model-name">{name}</div>
        <h3>{title}</h3>
        <small>{conf:.0%} confidence &nbsp;•&nbsp; spam probability {prob:.0%}</small>
        <div class="bar"><div style="width:{prob*100:.0f}%; background:{color};"></div></div>
    </div>
    """, unsafe_allow_html=True)


def top_spam_words(X, n=6):
    lr = models["Logistic Regression"]
    idx = X.nonzero()[1]
    if len(idx) == 0:
        return []
    vals = X.toarray()[0][idx] * lr.coef_[0][idx]
    words = vec.get_feature_names_out()[idx]
    order = np.argsort(vals)[::-1][:n]
    return [(words[i], vals[i]) for i in order if vals[i] > 0]


with st.sidebar:
    st.header("About")
    st.write("A machine learning project that detects spam emails using TF-IDF and two classifiers.")
    st.metric("Logistic Regression accuracy", "98%")
    st.metric("Naive Bayes accuracy", "95%")
    st.caption("Trained on the Enron spam dataset (~5,000 emails).")

st.markdown("""
<div class="hero">
    <h1>📧 Spam Email Detector</h1>
    <p>Paste an email in English and find out if it's spam.</p>
</div>
""", unsafe_allow_html=True)

choice = st.radio("Model", ["Logistic Regression", "Naive Bayes", "Compare both"], horizontal=True)

st.write("Try an example:")
c1, c2, c3 = st.columns(3)
c1.button("🎁 Spam", on_click=set_example, args=(SPAM_EX,), use_container_width=True)
c2.button("💼 Normal", on_click=set_example, args=(HAM_EX,), use_container_width=True)
c3.button("🎣 Phishing", on_click=set_example, args=(PHISH_EX,), use_container_width=True)

email = st.text_area("Email text", key="email", height=220,
                     placeholder="Subject: ...\n\nHi, ...")

if st.button("Check email", type="primary", use_container_width=True):
    cleaned = clean(email)
    if not cleaned:
        st.warning("Please enter some text.")
    else:
        X = vec.transform([cleaned])
        names = list(models) if choice == "Compare both" else [choice]
        for name in names:
            show_result(name, models[name].predict_proba(X)[0][1])

        words = top_spam_words(X)
        if words:
            with st.expander("Why? Words that pushed it toward spam"):
                st.write(", ".join(f"**{w}**" for w, _ in words))

st.caption("Built Navie bayes & logistic regression")
