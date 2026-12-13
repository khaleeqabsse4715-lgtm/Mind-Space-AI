import time, joblib, streamlit as st
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Mind Space", page_icon="🧠")


@st.cache_resource
def load():
       return joblib.load(BASE / "models" / "mood_model.joblib"), joblib.load(BASE / "models" / "themes.joblib")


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

st.title("🧠 Mind Space")
st.caption("A student well-being helper. It is **not** therapy or diagnosis, and its predictions **can be wrong**. "
           "Do not use it for medical, legal or financial decisions.")

if "history" not in st.session_state:
    st.session_state.history = []

text = st.text_area("How are you feeling right now?", placeholder="e.g. I'm worried about my exam tomorrow")

if st.button("Analyse"):
    clean = text.strip()
    st.session_state.pop("pending", None)
    if len(clean) < 5:
        st.warning("Please write a bit more (at least a few words).")
    elif any(k in clean.lower() for k in CRISIS):
        st.error("It sounds like you may be going through something very serious. Please contact a trusted person, "
                 "a family member, or a local helpline or emergency service right now. You do not have to face this alone.")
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
    st.write(f"Related theme keywords: *{th['themes'][cluster]}*")
    st.subheader("Suggestions")
    for r in RECS[mood]:
        st.write("• " + r)
    st.caption(f"Response time: {ms:.0f} ms")
    if st.button("Save to session history"):
        st.session_state.history.append((clean, mood))

if st.session_state.history:
    st.subheader("This session's mood history")
    for t, m in st.session_state.history:
        st.write(f"- {m}: {t}")
