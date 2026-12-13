# Mind Space: AI-Powered Mood Support for Students

CS-451 Artificial Intelligence, IIUI | Track B (Product)

**Team:** Khaleeqa Kamran (team lead, 4715-FOC/BSSE/F23) and Hania Jadoon (4602-FOC/BSSE/F23)

**Live demo:** (https://mind-space-ai-5bvshejde2g7urdekpqqwz.streamlit.app/)

## Problem and user
IIUI undergraduates often feel stressed during exam periods but find it hard to name their mood
and choose a simple coping action. Mind Space reads a short text entry, predicts the mood, and
suggests small self-care actions. It gives general well-being support only. It is not therapy
or diagnosis.

## Techniques
1. Supervised text classification: TF-IDF features with Logistic Regression and a Decision Tree,
   compared against a majority-class baseline.
2. Clustering: KMeans on TF-IDF text (6 clusters) to show experimental theme keywords.

## Features
- Mood detection from text (Joy, Sadness, Anger, Anxiety, Neutral) with a confidence score
- "Not sure" fallback: if confidence is below 0.45 the user picks their mood
- Users can correct a wrong prediction
- Suggestions per mood, daily affirmations, resource library, session-only mood history
- Crisis-phrase check that shows a help message instead of suggestions
- Notice that outputs can be wrong and are not medical, legal or financial advice

## Data
GoEmotions (Google Research, Reddit comments). Single-label examples only, grouped into
5 moods. See `data/README.md` for the mapping and licence. Split: 70% train, 15% validation,
15% test, stratified, seed 42. No personal data is used or stored.

## Results (test set, used once)
| Model | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Majority-class baseline | 0.429 | 0.120 |
| Logistic Regression (selected on validation) | 0.694 | 0.639 |
| Decision Tree | 0.611 | 0.483 |

Prediction time: about 1.1 ms per prediction (Colab). Time in the deployed app: TODO.
Full details, error analysis and limitations are in the final report (`reports/`).

## Model summary
- **Intended use:** general well-being support for students; not for diagnosis or treatment.
- **Training data:** GoEmotions, 5 grouped moods, 26,119 training examples.
- **Metrics:** accuracy and macro-F1; confusion matrix and per-mood scores in the report.
- **Known limits:** Reddit text may not match student language; the Anxiety class is small
  (658 examples); short or sarcastic text is often misclassified; the theme clusters are
  generic and experimental; the crisis check is keyword-based and can miss phrasing.


## Setup and run
```
pip install -r mindspace/app/requirements.txt
python mindspace/src/train.py # optional: retrains and saves models (needs: pip install datasets matplotlib)
streamlit run mindspace/app/app.py
```

## Results
## Results (test set, used once)
| Model | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Majority-class baseline | 0.429 | 0.120 |
| Logistic Regression (selected on validation) | 0.694 | 0.639 |
| Decision Tree | 0.611 | 0.483 |

## Model summary
- Intended use: general well-being support for students, not diagnosis or treatment.
- Training data: GoEmotions (Reddit comments), grouped into 5 moods, 26,119 training examples.
- Metrics: accuracy and macro-F1 (0.694 and 0.639 on the test set); per-mood scores are in the report.
- Known limits: Reddit text may not match student language; the Anxiety class is small
  (658 examples); short or sarcastic text is often misclassified; the theme clusters are
  generic; the crisis check is keyword-based and can miss other wording.
## Limitations
The data is Reddit text, so it may not match how IIUI students write, and short or sarcastic sentences are
often misclassified. The theme clusters are generic and experimental. The crisis check only
looks for fixed phrases and can miss other wording. Affirmations, suggestions and resources are
fixed lists.
