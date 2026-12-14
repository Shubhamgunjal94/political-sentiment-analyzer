from typing import Dict, List
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer


POLITICAL_LEXICON_UPDATES = {
    "scam": -3.2,
    "ghotala": -3.2,
    "corruption": -3.1,
    "corrupt": -3.1,
    "bhrashtachar": -3.1,
    "protest": -1.8,
    "protests": -1.8,
    "andolan": -1.5,
    "backlash": -2.4,
    "controversy": -2.0,
    "vivad": -1.8,
    "crisis": -2.5,
    "failure": -2.6,
    "unemployment": -2.2,
    "berozgari": -2.3,
    "inflation": -2.0,
    "mehangai": -2.2,
    "allegations": -1.9,
    "arrested": -2.2,
    "resign": -2.1,
    "resignation": -2.0,
    "reform": 1.6,
    "reforms": 1.6,
    "development": 2.0,
    "vikas": 2.2,
    "growth": 2.1,
    "welfare": 1.8,
    "samarthan": 1.9,
    "manifesto": 0.4,
    "victory": 2.7,
    "jeet": 2.3,
    "landslide": 2.3,
    "boost": 1.9,
    "initiative": 1.5,
    "yojana": 1.4,
    "breakthrough": 2.4,
    "endorsement": 1.8,
}

POLICY_THEMES = {
    "Economy & Jobs": [
        "economy", "economic", "jobs", "employment", "unemployment", "berozgari",
        "inflation", "mehangai", "gdp", "tax", "budget", "market", "business", "investment",
    ],
    "Governance & Integrity": [
        "corruption", "scam", "ghotala", "probe", "court", "supreme court", "election commission",
        "transparency", "bill", "act", "parliament", "policy", "reform", "arrest",
    ],
    "Infrastructure & Welfare": [
        "infrastructure", "road", "metro", "rail", "highway", "welfare", "yojana",
        "housing", "scheme", "vikas", "development", "power", "energy", "water",
    ],
    "Healthcare & Education": [
        "health", "hospital", "doctor", "medical", "education", "school", "university",
        "student", "exam", "scholarship", "skill",
    ],
    "Security & Foreign Policy": [
        "security", "defense", "defence", "border", "police", "law and order",
        "foreign", "diplomacy", "trade", "pact", "summit",
    ],
}

EMOTION_KEYWORDS = {
    "Anger / Protest": [
        "anger", "angry", "furious", "outrage", "protest", "protests", "backlash",
        "scam", "ghotala", "corruption", "corrupt", "shame", "fail", "failure",
    ],
    "Support / Optimism": [
        "support", "samarthan", "victory", "jeet", "boost", "growth", "vikas",
        "development", "welfare", "reform", "reforms", "breakthrough", "hope", "welcomed",
    ],
    "Concern / Risk": [
        "concern", "concerned", "risk", "threat", "crisis", "inflation", "mehangai",
        "unemployment", "berozgari", "warning", "slump", "slowdown", "debt",
    ],
    "Controversy / Debate": [
        "controversy", "vivad", "allegations", "row", "clash", "debate", "criticism",
        "criticize", "opposition", "dispute", "summoned",
    ],
}


class PoliticalSentimentEngine:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.analyzer.lexicon.update(POLITICAL_LEXICON_UPDATES)

    @staticmethod
    def detect_policy_theme(text: str) -> str:
        lower = (text or "").lower()
        best_theme = "General Politics"
        best_hits = 0
        for theme, keywords in POLICY_THEMES.items():
            hits = sum(1 for kw in keywords if kw in lower)
            if hits > best_hits:
                best_hits = hits
                best_theme = theme
        return best_theme

    @staticmethod
    def detect_emotion(text: str, sentiment_label: str) -> str:
        lower = (text or "").lower()
        scores = {emo: sum(1 for kw in kws if kw in lower) for emo, kws in EMOTION_KEYWORDS.items()}
        top_emo = max(scores, key=scores.get)
        if scores[top_emo] > 0:
            return top_emo
        if sentiment_label == "Positive":
            return "Support / Optimism"
        if sentiment_label == "Negative":
            return "Concern / Risk"
        return "Neutral / Factual"

    def predict_single(self, text: str) -> Dict:
        scores = self.analyzer.polarity_scores(text or "")
        compound = scores["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        emotion = self.detect_emotion(text or "", label)
        policy_theme = self.detect_policy_theme(text or "")

        return {
            "sentiment_label": label,
            "emotion_label": emotion,
            "policy_theme": policy_theme,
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
    def extract_top_keywords(
        df: pd.DataFrame,
        sentiment_filter: str = None,
        top_n: int = 12,
        ngram_range: tuple = (1, 2),
    ) -> pd.DataFrame:
        if isinstance(ngram_range, list):
            ngram_range = tuple(ngram_range)
        elif not isinstance(ngram_range, tuple) or len(ngram_range) != 2:
            ngram_range = (1, 2)

        if df.empty:
            return pd.DataFrame(columns=["keyword", "score"])
        subset = df if not sentiment_filter or sentiment_filter == "All" else df[df["sentiment_label"] == sentiment_filter]
        if len(subset) < 2:
            return pd.DataFrame(columns=["keyword", "score"])

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=ngram_range,
            max_features=250,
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
