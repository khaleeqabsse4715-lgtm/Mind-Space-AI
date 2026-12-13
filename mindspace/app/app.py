import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Mind Space", page_icon="🌊", layout="centered")


@st.cache_resource
def load():
    return (joblib.load(BASE / "models" / "mood_model.joblib"),
            joblib.load(BASE / "models" / "themes.joblib"))


model, th = load()

CRISIS = ["kill myself", "suicide", "end my life", "want to die", "self harm", "self-harm",
          "hurt myself", "don't want to live", "dont want to live"]
THRESHOLD = 0.45

MOOD_COLOR = {"Joy": "#E0A526", "Sadness": "#4F7CAC", "Anger": "#B5483A",
              "Anxiety": "#7B6BA8", "Neutral": "#8A9A9B"}

RECS = {
    "Joy": ["Write down what went well today.", "Share the good mood with a friend.", "Keep your routine going."],
    "Sadness": ["Take a short walk outside.", "Talk to someone you trust.", "Try 5 minutes of slow breathing."],
    "Anger": ["Pause and breathe: 4 seconds in, 6 seconds out.", "Step away for 10 minutes.", "Write down what triggered you."],
    "Anxiety": ["Try box breathing: 4-4-4-4 for 2 minutes.", "Break your study task into 3 small steps.", "Ground yourself: name 5 things you can see."],
    "Neutral": ["Do a quick check-in: how is your body feeling?", "Plan one small thing to look forward to."],
}

AFFIRMATIONS = [
    "I can take this one step at a time.",
    "One hard day does not define my whole semester.",
    "I am allowed to rest and still be working hard.",
    "Progress counts, even when it is small.",
    "I have handled difficult things before.",
    "It is okay to ask for help.",
    "I do not have to be perfect to be doing well.",
]

RESOURCES = {
    "Exam stress": [
        "Split your revision into 25-minute blocks with 5-minute breaks.",
        "Make a short list of the three most important topics for today.",
        "Sleep matters: avoid all-night study before an exam.",
    ],
    "Breathing and relaxation": [
        "Box breathing: breathe in 4, hold 4, out 4, hold 4. Repeat for 2 minutes.",
        "Slow breathing: in for 4 seconds, out for 6 seconds, for 5 minutes.",
        "Progressive relaxation: tense and release each muscle group from feet to head.",
    ],
    "Sleep and routine": [
        "Keep a regular sleep and wake time, even in exam weeks.",
        "Put your phone away 30 minutes before bed.",
        "Take a short walk or stretch break during the day.",
    ],
    "When to get extra help": [
        "If low mood or anxiety lasts for weeks or affects daily life, talk to a doctor or counsellor.",
        "Check whether your university has a counselling service and use it.",
        "Talk to a trusted friend or family member. You do not have to handle things alone.",
        "In an emergency, contact local emergency services.",
    ],
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Figtree:wght@400;500;600&display=swap');

.stApp {background: #EEF2F1;}
.block-container {max-width: 720px; padding-top: 2rem; padding-bottom: 4rem;}
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"] {
    font-family: 'Figtree', 'Segoe UI', sans-serif; color: #1E2A32;
}
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif; color: #1E2A32; letter-spacing: -0.01em;
}

.ms-logo {font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 2.6rem;
          line-height: 1.05; color: #0F5C5C; margin: 0;}
.ms-tag {margin: 0.35rem 0 0.9rem 0; font-size: 1.05rem; color: #44565C !important;}
.ms-tide {display: flex; height: 6px; border-radius: 3px; overflow: hidden; margin-bottom: 1.1rem;}
.ms-tide span {flex: 1;}

.ms-notice {border-left: 4px solid #E8C98F; background: #FBFCFB; padding: 0.7rem 1rem;
            border-radius: 0 8px 8px 0; font-size: 0.92rem; margin-bottom: 1rem; color: #44565C;}

.ms-result {background: #FBFCFB; border: 1px solid #D5DEDC; border-left: 8px solid #8A9A9B;
            border-radius: 6px 14px 14px 6px; padding: 1.1rem 1.3rem; margin: 0.8rem 0 0.4rem 0;}
.ms-result-name {font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 2.2rem;
                 line-height: 1.1; margin: 0; color: #1E2A32;}
.ms-result-sub {margin: 0.2rem 0 0.7rem 0; color: #44565C !important;}
.ms-bar {height: 8px; background: #E3EAE8; border-radius: 4px; overflow: hidden;}
.ms-bar div {height: 100%; border-radius: 4px;}

.ms-row {display: flex; align-items: flex-start; gap: 0.75rem; padding: 0.7rem 0.2rem;
         border-bottom: 1px solid #D5DEDC; font-size: 1.02rem;}
.ms-dot {flex: 0 0 12px; height: 12px; margin-top: 0.4rem; border-radius: 50%;}

.ms-quote {font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.9rem; line-height: 1.25;
           color: #0F5C5C; padding: 1rem 0 1rem 1.1rem; border-left: 4px solid #0F5C5C; margin: 0.6rem 0 1rem 0;}

button[data-baseweb="tab"] {font-family: 'Figtree', sans-serif; font-size: 1rem; color: #5B6B70;}
button[data-baseweb="tab"][aria-selected="true"] {color: #0F5C5C; font-weight: 600;}
div[data-baseweb="tab-highlight"] {background-color: #0F5C5C;}
div[data-baseweb="tab-border"] {background-color: #D5DEDC;}

div.stButton > button {border-radius: 8px; border: 1px solid #0F5C5C; color: #0F5C5C; background: #FBFCFB;
                       font-weight: 600; padding: 0.55rem 1rem;}
div.stButton > button:hover {border-color: #0A4242; color: #0A4242; background: #F1F6F5;}
div.stButton > button[kind="primary"] {background: #0F5C5C; color: #FFFFFF; border: 1px solid #0F5C5C;}
div.stButton > button[kind="primary"]:hover {background: #0A4242; color: #FFFFFF;}
div.stButton > button:focus-visible {outline: 3px solid #E8C98F; outline-offset: 2px;}

.stTextArea textarea {background: #FBFCFB; color: #1E2A32; border: 1px solid #C4D0CE; border-radius: 10px; font-size: 1.02rem;}
div[data-baseweb="select"] > div {background: #FBFCFB; border-color: #C4D0CE; border-radius: 8px;}
details {background: #FBFCFB; border: 1px solid #D5DEDC !important; border-radius: 10px;}
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)

tide = "".join(f'<span style="background:{c}"></span>' for c in MOOD_COLOR.values())
st.markdown(
    f"""
    <p class="ms-logo">Mind Space</p>
    <p class="ms-tag">Check in with how you feel and get one small thing to try next.</p>
    <div class="ms-tide">{tide}</div>
    <div class="ms-notice">Mind Space is not therapy or diagnosis. Its predictions can be wrong, and it must
    not be used for medical, legal or financial decisions.</div>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

tab_mood, tab_aff, tab_res, tab_hist, tab_about = st.tabs(
    ["Mood check", "Affirmation", "Resources", "History", "About"])

# ------------------------------------------------------------------ Mood check
with tab_mood:
    text = st.text_area("How are you feeling right now?", height=110,
                        placeholder="For example: I’m worried about my exam tomorrow")

    if st.button("Check my mood", type="primary", use_container_width=True):
        clean = text.strip()
        st.session_state.pop("pending", None)
        if len(clean) < 5:
            st.warning("Write a few more words so the model has something to work with.")
        elif any(k in clean.lower() for k in CRISIS):
            st.error("It sounds like you may be going through something very serious. Please contact a trusted "
                     "person, a family member, or a local helpline or emergency service right now. "
                     "You do not have to face this alone.")
        else:
            t0 = time.time()
            proba = model.predict_proba([clean])[0]
            mood = model.classes_[proba.argmax()]
            conf = float(proba.max())
            cluster = int(th["km"].predict(th["vec"].transform([clean]))[0])
            ms = (time.time() - t0) * 1000
            st.session_state.pending = (mood, conf, cluster, ms, clean, list(model.classes_), list(proba))

    if "pending" in st.session_state:
        mood, conf, cluster, ms, clean, classes, proba = st.session_state.pending
        moods = list(RECS.keys())

        if conf < THRESHOLD:
            st.info(f"I’m not sure how you feel (confidence {conf:.0%}). Pick the mood that fits best:")
            mood = st.selectbox("Your mood", moods)
        else:
            color = MOOD_COLOR[mood]
            st.markdown(
                f"""
                <div class="ms-result" style="border-left-color:{color}">
                  <p class="ms-result-name">{mood}</p>
                  <p class="ms-result-sub">The model is {conf:.0%} sure. You know best, so correct it if needed.</p>
                  <div class="ms-bar"><div style="width:{conf*100:.0f}%; background:{color}"></div></div>
                </div>
                """,
                unsafe_allow_html=True)
            mood = st.selectbox("This is how I actually feel", moods, index=moods.index(mood))

        with st.expander("See the model’s confidence for every mood"):
            chart = pd.DataFrame({"Mood": classes, "Probability": proba}).set_index("Mood")
            st.bar_chart(chart, color="#0F5C5C")
            st.caption(f"Experimental text-cluster keywords: {th['themes'][cluster]}")

        st.subheader("Try one of these")
        rows = "".join(
            f'<div class="ms-row"><span class="ms-dot" style="background:{MOOD_COLOR[mood]}"></span>'
            f'<span>{r}</span></div>' for r in RECS[mood])
        st.markdown(rows, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1])
        c1.caption(f"Response time: {ms:.0f} ms")
        if c2.button("Save to this session", use_container_width=True):
            st.session_state.history.append(
                {"Time": datetime.now().strftime("%H:%M"), "Mood": mood, "Entry": clean})
            st.success("Saved for this session only.")

# ------------------------------------------------------------------ Affirmation
with tab_aff:
    st.subheader("A thought for today")
    if "affirm" not in st.session_state:
        st.session_state.affirm = random.choice(AFFIRMATIONS)
    st.markdown(f'<div class="ms-quote">{st.session_state.affirm}</div>', unsafe_allow_html=True)
    if st.button("Show another"):
        st.session_state.affirm = random.choice(AFFIRMATIONS)
        st.rerun()

# ------------------------------------------------------------------ Resources
with tab_res:
    st.subheader("Self-care library")
    st.caption("General tips. They are not medical advice.")
    for title, tips in RESOURCES.items():
        with st.expander(title):
            for t in tips:
                st.write("• " + t)

# ------------------------------------------------------------------ History
with tab_hist:
    st.subheader("This session")
    st.caption("Kept only while this page is open. Nothing is saved on a server.")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.bar_chart(hist["Mood"].value_counts(), color="#0F5C5C")
    else:
        st.write("No entries yet. Save one from the Mood check tab.")

# ------------------------------------------------------------------ About
with tab_about:
    st.subheader("About Mind Space")
    st.write("Mind Space predicts one of five moods (Joy, Sadness, Anger, Anxiety, Neutral) from a short text. "
             "It uses TF-IDF features and Logistic Regression trained on the GoEmotions dataset, and KMeans "
             "clustering adds experimental text-theme keywords.")
    st.write("**Limits:** the model was trained on Reddit text, so it may not match how every student writes. "
             "Short or sarcastic sentences are often misclassified, and the crisis check looks for fixed phrases only.")
    st.write("**Privacy:** your text is used only to make the prediction during this session and is not stored.")
    st.caption("CS-451 Artificial Intelligence, IIUI. Team: Khaleeqa Kamran and Hania Jadoon.")
    st.write("**Limits:** trained on Reddit text, so it may not match how every student writes; short or sarcastic "
             "sentences are often misclassified; the crisis check looks for fixed phrases only.")
    st.write("**Privacy:** your text is used only to make the prediction in this session and is not stored.")
    st.caption("CS-451 Artificial Intelligence, IIUI. Team: Khaleeqa Kamran and Hania Jadoon.")
