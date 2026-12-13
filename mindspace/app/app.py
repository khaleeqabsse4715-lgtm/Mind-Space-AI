import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Mind Space", page_icon="🧠", layout="centered")


@st.cache_resource
def load():
    return (joblib.load(BASE / "models" / "mood_model.joblib"),
            joblib.load(BASE / "models" / "themes.joblib"))


model, th = load()

CRISIS = ["kill myself", "suicide", "end my life", "want to die", "self harm", "self-harm",
          "hurt myself", "don't want to live", "dont want to live"]
THRESHOLD = 0.45

EMOJI = {"Joy": "😊", "Sadness": "😢", "Anger": "😠", "Anxiety": "😰", "Neutral": "😐"}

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
    "📚 Exam stress": [
        "Split your revision into 25-minute blocks with 5-minute breaks.",
        "Make a short list of the three most important topics for today.",
        "Sleep matters: avoid all-night study before an exam.",
    ],
    "🌬️ Breathing and relaxation": [
        "Box breathing: breathe in 4, hold 4, out 4, hold 4. Repeat for 2 minutes.",
        "Slow breathing: in for 4 seconds, out for 6 seconds, for 5 minutes.",
        "Progressive relaxation: tense and release each muscle group from feet to head.",
    ],
    "🌙 Sleep and routine": [
        "Keep a regular sleep and wake time, even in exam weeks.",
        "Put your phone away 30 minutes before bed.",
        "Take a short walk or stretch break during the day.",
    ],
    "🤝 When to get extra help": [
        "If low mood or anxiety lasts for weeks or affects daily life, talk to a doctor or counsellor.",
        "Check whether your university has a counselling service and use it.",
        "Talk to a trusted friend or family member. You do not have to handle things alone.",
        "In an emergency, contact local emergency services.",
    ],
}

# Calm teal / sky theme. Change these to restyle the whole app.
PRIMARY = "#0f766e"      # deep teal (buttons, tab highlight)
PRIMARY_LIGHT = "#14b8a6"
ACCENT = "#0ea5e9"       # sky blue (tips)

st.markdown(
    f"""
    <style>
    .block-container {{max-width: 760px; padding-top: 1.5rem;}}
    .ms-hero {{padding: 1.4rem 1.6rem; border-radius: 16px; color: white;
              background: linear-gradient(135deg, #0f766e 0%, #14b8a6 55%, #38bdf8 100%);
              margin-bottom: 0.8rem;}}
    .ms-hero h1 {{margin: 0; font-size: 2rem; color: white;}}
    .ms-hero p {{margin: 0.3rem 0 0 0; opacity: 0.95;}}
    .ms-card {{padding: 1rem 1.2rem; border-radius: 14px; margin: 0.4rem 0;
              background: rgba(20, 184, 166, 0.10); border: 1px solid rgba(20, 184, 166, 0.35);}}
    .ms-mood {{font-size: 1.6rem; font-weight: 700; margin: 0;}}
    .ms-tip {{padding: 0.7rem 1rem; border-radius: 10px; margin: 0.3rem 0;
             background: rgba(14, 165, 233, 0.10); border-left: 4px solid {ACCENT};}}
    .ms-note {{font-size: 0.85rem; opacity: 0.75;}}

    /* Streamlit widgets in the theme colour */
    .stButton > button[kind="primary"] {{background-color: {PRIMARY}; border-color: {PRIMARY}; color: white;}}
    .stButton > button[kind="primary"]:hover {{background-color: {PRIMARY_LIGHT}; border-color: {PRIMARY_LIGHT};}}
    .stButton > button:not([kind="primary"]):hover {{border-color: {PRIMARY}; color: {PRIMARY};}}
    button[data-baseweb="tab"][aria-selected="true"] {{color: {PRIMARY};}}
    div[data-baseweb="tab-highlight"] {{background-color: {PRIMARY};}}
    .stProgress > div > div > div > div {{background-color: {PRIMARY_LIGHT};}}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ms-hero">
      <h1>🧠 Mind Space</h1>
      <p>A student well-being helper: check your mood, get small self-care ideas.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info("Mind Space is **not** therapy or diagnosis. Its predictions **can be wrong**, and it must not be used "
        "for medical, legal or financial decisions.", icon="ℹ️")

if "history" not in st.session_state:
    st.session_state.history = []

tab_mood, tab_aff, tab_res, tab_hist, tab_about = st.tabs(
    ["💬 Mood check", "✨ Affirmation", "📖 Resources", "📈 History", "ℹ️ About"])

# ------------------------------------------------------------------ Mood check
with tab_mood:
    text = st.text_area("How are you feeling right now?", height=110,
                        placeholder="e.g. I'm worried about my exam tomorrow")

    if st.button("Analyse my mood", type="primary", use_container_width=True):
        clean = text.strip()
        st.session_state.pop("pending", None)
        if len(clean) < 5:
            st.warning("Please write a bit more (at least a few words).")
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
            st.info(f"I'm not sure how you feel (confidence {conf:.0%}). Please pick your mood:")
            mood = st.selectbox("Your mood", moods)
        else:
            st.markdown(
                f'<div class="ms-card"><p class="ms-mood">{EMOJI[mood]} {mood}</p>'
                f'<span class="ms-note">Detected mood, confidence {conf:.0%}</span></div>',
                unsafe_allow_html=True)
            st.progress(conf)
            st.caption("Not right? Choose the mood that fits you:")
            mood = st.selectbox("Correct mood", moods, index=moods.index(mood))

        with st.expander("See how confident the model is for each mood"):
            chart = pd.DataFrame({"Mood": classes, "Probability": proba}).set_index("Mood")
            st.bar_chart(chart, color=PRIMARY_LIGHT)
            st.caption(f"Experimental text-cluster keywords: {th['themes'][cluster]}")

        st.subheader(f"{EMOJI[mood]} Suggestions for you")
        for r in RECS[mood]:
            st.markdown(f'<div class="ms-tip">{r}</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1])
        c1.caption(f"Response time: {ms:.0f} ms")
        if c2.button("Save to session history", use_container_width=True):
            st.session_state.history.append(
                {"Time": datetime.now().strftime("%H:%M"), "Mood": mood, "Entry": clean})
            st.success("Saved for this session only.")

# ------------------------------------------------------------------ Affirmation
with tab_aff:
    st.subheader("Daily affirmation")
    if "affirm" not in st.session_state:
        st.session_state.affirm = random.choice(AFFIRMATIONS)
    st.markdown(f'<div class="ms-card"><p class="ms-mood">“{st.session_state.affirm}”</p></div>',
                unsafe_allow_html=True)
    if st.button("Show another"):
        st.session_state.affirm = random.choice(AFFIRMATIONS)
        st.rerun()

# ------------------------------------------------------------------ Resources
with tab_res:
    st.subheader("Resource library")
    st.caption("General self-care tips. These are not medical advice.")
    for title, tips in RESOURCES.items():
        with st.expander(title):
            for t in tips:
                st.write("• " + t)

# ------------------------------------------------------------------ History
with tab_hist:
    st.subheader("This session's mood history")
    st.caption("Stored only while this page is open. Nothing is saved on a server.")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.bar_chart(hist["Mood"].value_counts(), color=PRIMARY_LIGHT)
    else:
        st.write("No entries yet. Save a mood from the Mood check tab.")

# ------------------------------------------------------------------ About
with tab_about:
    st.subheader("About Mind Space")
    st.write("Mind Space predicts one of five moods (Joy, Sadness, Anger, Anxiety, Neutral) from a short text, "
             "using a TF-IDF and Logistic Regression model trained on the GoEmotions dataset. "
             "KMeans clustering adds experimental text-theme keywords.")
    st.write("**Limits:** trained on Reddit text, so it may not match how every student writes; short or sarcastic "
             "sentences are often misclassified; the crisis check looks for fixed phrases only.")
    st.write("**Privacy:** your text is used only to make the prediction in this session and is not stored.")
    st.caption("CS-451 Artificial Intelligence, IIUI. Team: Khaleeqa Kamran and Hania Jadoon.")
  
