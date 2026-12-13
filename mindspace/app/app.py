import random
import time
from pathlib import Path

import joblib
import streamlit as st

BASE = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Mind Space", page_icon="🧠")


@st.cache_resource
def load():
    return (joblib.load(BASE / "models" / "mood_model.joblib"),
            joblib.load(BASE / "models" / "themes.joblib"))


model, th = load()

CRISIS = ["kill myself", "suicide", "end my life", "want to die", "self harm", "self-harm",
          "hurt myself", "don't want to live", "dont want to live"]
THRESHOLD = 0.45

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

if "history" not in st.session_state:
    st.session_state.history = []

st.title("🧠 Mind Space")
st.caption("A student well-being helper. It is **not** therapy or diagnosis, and its predictions **can be wrong**. "
           "Do not use it for medical, legal or financial decisions.")

page = st.sidebar.radio("Menu", ["Mood check", "Daily affirmation", "Resource library", "Session history"])


def mood_check():
    text = st.text_area("How are you feeling right now?", placeholder="e.g. I'm worried about my exam tomorrow")

    if st.button("Analyse"):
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
            conf = proba.max()
            cluster = int(th["km"].predict(th["vec"].transform([clean]))[0])
            ms = (time.time() - t0) * 1000
            st.session_state.pending = (mood, conf, cluster, ms, clean)

    if "pending" in st.session_state:
        mood, conf, cluster, ms, clean = st.session_state.pending
        moods = list(RECS.keys())
        if conf < THRESHOLD:
            st.info(f"I'm not sure how you feel (confidence {conf:.0%}). Please pick your mood:")
            mood = st.selectbox("Your mood", moods)
        else:
            st.success(f"Detected mood: **{mood}** (confidence {conf:.0%})")
            st.caption("Wrong? Choose a different mood below.")
            mood = st.selectbox("Correct mood", moods, index=moods.index(mood))
        st.caption(f"Experimental text-cluster keywords: {th['themes'][cluster]}")
        st.subheader("Suggestions")
        for r in RECS[mood]:
            st.write("• " + r)
        st.caption(f"Response time: {ms:.0f} ms")
        if st.button("Save to session history"):
            st.session_state.history.append((clean, mood))
            st.success("Saved for this session only.")


def affirmation():
    st.subheader("Daily affirmation")
    if "affirm" not in st.session_state:
        st.session_state.affirm = random.choice(AFFIRMATIONS)
    st.info(st.session_state.affirm)
    if st.button("Show another"):
        st.session_state.affirm = random.choice(AFFIRMATIONS)
        st.rerun()


def resources():
    st.subheader("Resource library")
    st.caption("General self-care tips. These are not medical advice.")
    for title, tips in RESOURCES.items():
        with st.expander(title):
            for t in tips:
                st.write("• " + t)


def history():
    st.subheader("This session's mood history")
    st.caption("Stored only while this page is open. Nothing is saved on a server.")
    if st.session_state.history:
        for t, m in st.session_state.history:
            st.write(f"- **{m}**: {t}")
    else:
        st.write("No entries yet. Save a mood from the Mood check page.")


{"Mood check": mood_check, "Daily affirmation": affirmation,
 "Resource library": resources, "Session history": history}[page]()
