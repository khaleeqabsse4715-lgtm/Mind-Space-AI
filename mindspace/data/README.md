# Data

**Source:** GoEmotions (Google Research), loaded with Hugging Face `datasets`
(`google-research-datasets/go_emotions`, config `simplified`). Text comes from Reddit comments.

**Licence:** check the dataset card and write it here before submitting (the card lists Apache 2.0; confirm yourself).

**Use:** only single-label examples are kept. The 27 labels are grouped into 5 moods:

| Mood | GoEmotions labels |
|---|---|
| Joy | admiration, amusement, excitement, gratitude, joy, love, optimism, pride, relief |
| Sadness | sadness, grief, disappointment, remorse, embarrassment |
| Anger | anger, annoyance, disgust, disapproval |
| Anxiety | fear, nervousness |
| Neutral | neutral |

Labels not listed (e.g. confusion, curiosity, surprise) are dropped.
No data is stored in the repo; `src/train.py` downloads it. No personal data is used or collected.

**Known limits:** Reddit text, mostly English, may not match IIUI student language; annotator and community bias.
