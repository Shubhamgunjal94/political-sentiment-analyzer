
from typing import Dict, List
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer


POLITICAL_LEXICON_UPDATES = {
    "scam": -3.2,
    "corruption": -3.1,
    "corrupt": -3.1,
    "protest": -1.8,
    "protests": -1.8,
    "backlash": -2.4,
    "controversy": -2.0,
    "crisis": -2.5,
    "failure": -2.6,
    "unemployment": -2.2,
    "inflation": -2.0,
    "allegations": -1.9,
    "arrested": -2.2,
    "resign": -2.1,
    "resignation": -2.0,
    "reform": 1.6,
    "reforms": 1.6,
    "development": 2.0,
    "growth": 2.1,
    "welfare": 1.8,
    "manifesto": 0.4,
    "victory": 2.7,
    "landslide": 2.3,
    "boost": 1.9,
    "initiative": 1.5,
    "breakthrough": 2.4,
    "endorsement": 1.8,
}


class PoliticalSentimentEngine:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.analyzer.lexicon.update(POLITICAL_LEXICON_UPDATES)

    def predict_single(self, text: str) -> Dict:
        scores = self.analyzer.polarity_scores(text or "")
        compound = scores["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        return {
            "sentiment_label": label,
            "compound_score": round(compound, 4),
            "pos_score": round(scores["pos"], 4),
            "neu_score": round(scores["neu"], 4),
            "neg_score": round(scores["neg"], 4),
        }

    def enrich_records(self, records: List[Dict]) -> List[Dict]:
        enriched = []
        for rec in records:
            pred = self.predict_single(rec.get("text_clean") or rec.get("title", ""))
            merged = {**rec, **pred}
            enriched.append(merged)
        return enriched

    @staticmethod
    def extract_top_keywords(df: pd.DataFrame, sentiment_filter: str = None, top_n: int = 12) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["keyword", "score"])
        subset = df if not sentiment_filter or sentiment_filter == "All" else df[df["sentiment_label"] == sentiment_filter]
        if len(subset) < 2:
            return pd.DataFrame(columns=["keyword", "score"])

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(subset["title"].fillna(""))
            mean_scores = tfidf_matrix.mean(axis=0).A1
            terms = vectorizer.get_feature_names_out()
            kw_df = pd.DataFrame({"keyword": terms, "score": mean_scores})
            return kw_df.sort_values("score", ascending=False).head(top_n)
        except ValueError:
            return pd.DataFrame(columns=["keyword", "score"])
```[cite: 5]
