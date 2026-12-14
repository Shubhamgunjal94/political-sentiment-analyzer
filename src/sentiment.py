from typing import Dict, List
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer


# English + Hinglish/Romanized Hindi & Marathi domain lexicon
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
    "ghotala": -3.2,
    "bhrashtachar": -3.1,
    "andolan": -1.5,
    "morcha": -1.6,
    "vivad": -1.8,
    "berozgari": -2.3,
    "mehangai": -2.2,
    "mahagai": -2.2,
    "vikas": 2.2,
    "samarthan": 1.9,
    "jeet": 2.3,
    "vijay": 2.5,
    "yojana": 1.4,
}

# Devanagari (Hindi & Marathi) sentiment keywords for native script headlines
DEVANAGARI_LEXICON = {
    "घोटाला": -3.2,
    "भ्रष्टाचार": -3.1,
    "विरोध": -1.8,
    "आंदोलन": -1.7,
    "मोर्चा": -1.6,
    "संकट": -2.4,
    "विवाद": -1.9,
    "आरोप": -1.9,
    "गिरफ्तार": -2.2,
    "अटक": -2.2,
    "इस्तीफा": -2.0,
    "राजीनामा": -2.0,
    "बेरोजगारी": -2.3,
    "महंगाई": -2.2,
    "महागाई": -2.2,
    "नाकाम": -2.5,
    "अपयश": -2.5,
    "हंगामा": -1.8,
    "गोंधळ": -1.8,
    "नाराजगी": -2.0,
    "नाराजी": -2.0,
    "नुकसान": -2.0,
    "तोटा": -2.0,
    "निषेध": -2.1,
    "विकास": 2.3,
    "सुधार": 1.8,
    "सुधारणा": 1.8,
    "जीत": 2.6,
    "विजय": 2.6,
    "समर्थन": 2.0,
    "पाठिंबा": 2.0,
    "योजना": 1.5,
    "कल्याण": 1.9,
    "रोजगार": 1.9,
    "प्रगति": 2.1,
    "प्रगती": 2.1,
    "सफलता": 2.4,
    "यश": 2.4,
    "राहत": 2.0,
    "दिलासा": 2.0,
    "मंजूरी": 1.6,
    "मंजुरी": 1.6,
    "उद्घाटन": 1.5,
    "बढ़त": 2.0,
    "आघाडी": 2.0,
}

POLICY_THEMES = {
    "Economy & Jobs": [
        "economy", "economic", "jobs", "employment", "unemployment", "berozgari",
        "inflation", "mehangai", "mahagai", "gdp", "tax", "budget", "market", "business",
        "अर्थव्यवस्था", "रोजगार", "बेरोजगारी", "महंगाई", "महागाई", "बजट", "अर्थसंकल्प", "कर",
    ],
    "Governance & Integrity": [
        "corruption", "scam", "ghotala", "probe", "court", "supreme court", "election commission",
        "transparency", "bill", "act", "parliament", "policy", "reform", "arrest",
        "भ्रष्टाचार", "घोटाला", "सरकार", "संसद", "विधेयक", "कायदा", "न्यायालय", "निवडणूक", "चुनाव",
    ],
    "Infrastructure & Welfare": [
        "infrastructure", "road", "metro", "rail", "highway", "welfare", "yojana",
        "housing", "scheme", "vikas", "development", "power", "energy", "water",
        "विकास", "योजना", "मेट्रो", "रस्ते", "सड़क", "रेलवे", "पाणी", "पानी", "कल्याण",
    ],
    "Healthcare & Education": [
        "health", "hospital", "doctor", "medical", "education", "school", "university",
        "student", "exam", "scholarship", "skill",
        "शिक्षा", "शिक्षण", "शाळा", "स्कूल", "परीक्षा", "आरोग्य", "स्वास्थ्य", "अस्पताल", "रुग्णालय",
    ],
    "Security & Foreign Policy": [
        "security", "defense", "defence", "border", "police", "law and order",
        "foreign", "diplomacy", "trade", "pact", "summit",
        "सुरक्षा", "पोलीस", "पुलिस", "सीमा", "विदेश", "संरक्षण", "रक्षा",
    ],
}

EMOTION_KEYWORDS = {
    "Anger / Protest": [
        "anger", "angry", "furious", "outrage", "protest", "protests", "backlash",
        "scam", "ghotala", "corruption", "corrupt", "shame", "fail", "failure",
        "आंदोलन", "मोर्चा", "निषेध", "भ्रष्टाचार", "घोटाला", "नाराजगी", "नाराजी", "हंगामा", "गोंधळ",
    ],
    "Support / Optimism": [
        "support", "samarthan", "victory", "jeet", "boost", "growth", "vikas",
        "development", "welfare", "reform", "reforms", "breakthrough", "hope", "welcomed",
        "विकास", "समर्थन", "पाठिंबा", "जीत", "विजय", "यश", "सफलता", "दिलासा", "राहत", "प्रगती",
    ],
    "Concern / Risk": [
        "concern", "concerned", "risk", "threat", "crisis", "inflation", "mehangai",
        "unemployment", "berozgari", "warning", "slump", "slowdown", "debt",
        "संकट", "चिंता", "महंगाई", "महागाई", "बेरोजगारी", "नुकसान", "तोटा", "धोका", "खतरा",
    ],
    "Controversy / Debate": [
        "controversy", "vivad", "allegations", "row", "clash", "debate", "criticism",
        "criticize", "opposition", "dispute", "summoned",
        "विवाद", "आरोप", "टीका", "आलोचना", "विरोध", "चर्चा", "वाद",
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
        clean = text or ""
        scores = self.analyzer.polarity_scores(clean)
        compound = scores["compound"]

        # Blend Devanagari (Hindi / Marathi) keyword polarity if present
        deva_hits = [val for term, val in DEVANAGARI_LEXICON.items() if term in clean]
        if deva_hits:
            deva_raw = sum(deva_hits)
            deva_norm = max(-1.0, min(1.0, deva_raw / 4.0))
            if abs(compound) < 0.05:
                compound = deva_norm
            else:
                compound = max(-1.0, min(1.0, (compound + deva_norm) / 2.0))

            pos_share = round(max(0.0, deva_norm), 4) if deva_norm > 0 else scores["pos"]
            neg_share = round(abs(min(0.0, deva_norm)), 4) if deva_norm < 0 else scores["neg"]
            neu_share = round(max(0.0, 1.0 - pos_share - neg_share), 4)
        else:
            pos_share = scores["pos"]
            neg_share = scores["neg"]
            neu_share = scores["neu"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        emotion = self.detect_emotion(clean, label)
        policy_theme = self.detect_policy_theme(clean)

        return {
            "sentiment_label": label,
            "emotion_label": emotion,
            "policy_theme": policy_theme,
            "compound_score": round(compound, 4),
            "pos_score": round(pos_share, 4),
            "neu_score": round(neu_share, 4),
            "neg_score": round(neg_share, 4),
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
        if isinstance(ngram_range, list) and len(ngram_range) == 2:
            ngram_range = (int(ngram_range[0]), int(ngram_range[1]))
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
            token_pattern=r"(?u)\b(?:[a-zA-Z]{3,}|[\u0900-\u097F]{2,})\b",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(subset["title"].fillna(""))
            mean_scores = tfidf_matrix.mean(axis=0).A1
            terms = vectorizer.get_feature_names_out()
            kw_df = pd.DataFrame({"keyword": terms, "score": mean_scores})
            return kw_df.sort_values("score", ascending=False).head(top_n)
        except ValueError:
            return pd.DataFrame(columns=["keyword", "score"])
