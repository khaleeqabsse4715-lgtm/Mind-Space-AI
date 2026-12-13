# Mind Space: AI Mood Support for Students (Track B)

**Course:** CS-451 AI, IIUI | **Team:** Khaleeqa Kamran (lead, 4715-FOC/BSSE/F23), Hania Jadoon (4602-FOC/BSSE/F23)

**User:** IIUI undergraduates during exam periods.
**Problem:** Students struggle to name their mood and find a quick coping action.
**Demo link:** TODO

## Techniques
1. Supervised text classification: TF-IDF + Logistic Regression / Decision Tree (5 moods)
2. Clustering: KMeans on TF-IDF to give a theme for each entry

## Setup and run
```
pip install -r requirements.txt
python src/train.py
streamlit run app/app.py
```

## Results
TODO: paste the final numbers from reports/metrics.json

## Model summary
Intended use: general well-being support, not diagnosis. Training data: GoEmotions (see data/README.md). Metrics: TODO. Known limits: TODO.

## Limitations
TODO

## AI-use statement
TODO: tools used, what for, what we changed.
