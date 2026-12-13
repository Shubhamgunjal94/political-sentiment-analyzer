import time
from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st

from src.collector import collect_live_data
from src.database import SentimentDB
from src.sentiment import PoliticalSentimentEngine


st.set_page_config(
    page_title="Real-Time Political Sentiment Analyzer",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_services():
    return SentimentDB("political_sentiment.db"), PoliticalSentimentEngine()


db, engine = get_services()

COLOR_MAP = {
    "Positive": "#22C55E",
    "Neutral": "#94A3B8",
    "Negative": "#EF4444",
}

# --- SIDEBAR CONTROLS ---
st.sidebar.title("🗳️ Live Control Panel")
st.sidebar.markdown("Collect real-time political news & social media posts and monitor public sentiment.")

preset_topics = [
    "Indian Elections",
    "Union Budget India",
    "One Nation One Election",
    "AI Regulation Policy",
    "Custom Topic...",
]
selected_preset = st.sidebar.selectbox("Choose Political Topic", preset_topics)

if selected_preset == "Custom Topic...":
    topic = st.sidebar.text_input("Enter Political Topic / Leader / Bill", value="Maharashtra Politics")
else:
    topic = selected_preset

region = st.sidebar.selectbox("News Region", ["IN", "US"], index=0)
max_items = st.sidebar.slider("Max Posts per Source", min_value=10, max_value=50, value=30, step=5)

col_btn1, col_btn2 = st.sidebar.columns(2)
fetch_clicked = col_btn1.button("🔄 Fetch Live", use_container_width=True, type="primary")
clear_clicked = col_btn2.button("🗑️ Reset Topic", use_container_width=True)

auto_refresh = st.sidebar.toggle("Auto-Refresh Stream (60s)", value=False)

st.sidebar.divider()
st.sidebar.subheader("🧪 Live Text Tester")
sample_text = st.sidebar.text_area(
    "Test any political statement or headline:",
    placeholder="e.g., The new infrastructure bill will boost jobs and economic growth across states.",
    height=90,
)
if st.sidebar.button("Analyze Text", use_container_width=True) and sample_text.strip():
    res = engine.predict_single(sample_text.strip())
    badge_color = COLOR_MAP[res["sentiment_label"]]
    st.sidebar.markdown(
        f"**Sentiment:** <span style='color:{badge_color};font-weight:700'>{res['sentiment_label']}</span> "
        f"(Compound: `{res['compound_score']}`)",
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        f"Pos: {res['pos_score']} | Neu: {res['neu_score']} | Neg: {res['neg_score']}"
    )

if clear_clicked and topic.strip():
    db.clear_topic(topic)
    st.sidebar.success(f"Cleared stored records for '{topic}'.")


def run_ingestion(target_topic: str):
    with st.spinner(f"Fetching live news & social posts for '{target_topic}'..."):
        raw_records = collect_live_data(topic=target_topic, region=region, max_per_source=max_items)
        scored_records = engine.enrich_records(raw_records)
        added = db.insert_records(scored_records)
    return len(raw_records), added


existing_df = db.fetch_by_topic(topic)
if fetch_clicked or existing_df.empty:
    fetched_count, inserted_count = run_ingestion(topic)
    existing_df = db.fetch_by_topic(topic)
    if fetch_clicked:
        st.toast(f"Fetched {fetched_count} items ({inserted_count} new added).", icon="✅")

# --- MAIN DASHBOARD ---
st.title("📊 Real-Time Political Sentiment Analyzer")
st.caption(f"Tracking Topic: **{topic}** | Last Updated: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")

if existing_df.empty:
    st.warning("No live articles or posts found for this query right now. Try a broader political keyword or click 'Fetch Live'.")
    st.stop()

source_options = ["All Sources"] + sorted(existing_df["source_type"].unique().tolist())
selected_source = st.radio("Filter Feed Source:", source_options, horizontal=True)

df = existing_df if selected_source == "All Sources" else existing_df[existing_df["source_type"] == selected_source]
df = df.copy()
df["published_dt"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

# --- KPI ROW ---
total_posts = len(df)
pos_pct = (df["sentiment_label"] == "Positive").mean() * 100
neu_pct = (df["sentiment_label"] == "Neutral").mean() * 100
neg_pct = (df["sentiment_label"] == "Negative").mean() * 100
avg_compound = df["compound_score"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Tracked Posts", f"{total_posts}")
k2.metric("Positive Share", f"{pos_pct:.1f}%")
k3.metric("Neutral Share", f"{neu_pct:.1f}%")
k4.metric("Negative Share", f"{neg_pct:.1f}%")
k5.metric("Net Sentiment Index", f"{avg_compound:+.3f}")

st.divider()

# --- CHARTS ROW 1 ---
c1, c2 = st.columns([1, 1.4])

with c1:
    st.subheader("Sentiment Distribution")
    dist_df = df["sentiment_label"].value_counts().reset_index()
    dist_df.columns = ["Sentiment", "Count"]
    fig_pie = px.pie(
        dist_df,
        names="Sentiment",
        values="Count",
        hole=0.48,
        color="Sentiment",
        color_discrete_map=COLOR_MAP,
    )
    fig_pie.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=350)
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.subheader("News vs. Social Media Sentiment")
    comp_df = (
        existing_df.groupby(["source_type", "sentiment_label"])
        .size()
        .reset_index(name="Count")
    )
    fig_bar = px.bar(
        comp_df,
        x="source_type",
        y="Count",
        color="sentiment_label",
        barmode="group",
        color_discrete_map=COLOR_MAP,
        labels={"source_type": "Platform", "sentiment_label": "Sentiment"},
    )
    fig_bar.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=350)
    st.plotly_chart(fig_bar, use_container_width=True)

# --- CHARTS ROW 2: TIME SERIES & KEYWORDS ---
c3, c4 = st.columns([1.4, 1])

with c3:
    st.subheader("Sentiment Trend Over Time")
    ts_df = df.dropna(subset=["published_dt"]).copy()
    if not ts_df.empty:
        ts_df["time_bucket"] = ts_df["published_dt"].dt.floor("3h")
        trend = (
            ts_df.groupby(["time_bucket", "sentiment_label"])
            .size()
            .reset_index(name="Posts")
        )
        fig_line = px.line(
            trend,
            x="time_bucket",
            y="Posts",
            color="sentiment_label",
            markers=True,
            color_discrete_map=COLOR_MAP,
            labels={"time_bucket": "Time (UTC)", "Posts": "Post Volume"},
        )
        fig_line.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=350)
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.info("Not enough timestamped posts for trend plotting.")

with c4:
    st.subheader("Top TF-IDF Political Keywords")
    kw_filter = st.selectbox("Filter keywords by sentiment:", ["All", "Positive", "Negative", "Neutral"])
    kw_df = engine.extract_top_keywords(df, sentiment_filter=kw_filter, top_n=10)
    if not kw_df.empty:
        fig_kw = px.bar(
            kw_df.sort_values("score", ascending=True),
            x="score",
            y="keyword",
            orientation="h",
            labels={"score": "TF-IDF Importance", "keyword": ""},
            color_discrete_sequence=["#FF6B35"],
        )
        fig_kw.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=305)
        st.plotly_chart(fig_kw, use_container_width=True)
    else:
        st.info("Collect more posts to extract TF-IDF keyphrases.")

st.divider()

# --- LIVE FEED TABLE ---
st.subheader("📰 Live Collected Headlines & Posts")
sentiment_filter_table = st.multiselect(
    "Filter feed by Sentiment:",
    options=["Positive", "Neutral", "Negative"],
    default=["Positive", "Neutral", "Negative"],
)
filtered_feed = df[df["sentiment_label"].isin(sentiment_filter_table)][
    ["published_at", "source_type", "source_name", "sentiment_label", "compound_score", "title", "url"]
].head(50)

st.dataframe(
    filtered_feed,
    use_container_width=True,
    hide_index=True,
    column_config={
        "url": st.column_config.LinkColumn("Source Link", display_text="Open"),
        "compound_score": st.column_config.NumberColumn("Score", format="%.3f"),
        "published_at": "Published (UTC)",
        "source_type": "Channel",
        "source_name": "Publisher / Subreddit",
        "sentiment_label": "Sentiment",
        "title": "Headline / Post",
    },
)

if auto_refresh:
    time.sleep(60)
    run_ingestion(topic)
    st.rerun()
```[cite: 3]

---

### 2. `src/database.py`

```python
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict
import pandas as pd


class SentimentDB:
    def __init__(self, db_path: str = "political_sentiment.db"):
        self.db_path = db_path
        self._init_db()

    def _get_conn(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self):
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_name TEXT,
                    title TEXT NOT NULL,
                    text_clean TEXT,
                    url TEXT UNIQUE,
                    published_at TEXT,
                    collected_at TEXT,
                    sentiment_label TEXT,
                    compound_score REAL,
                    pos_score REAL,
                    neu_score REAL,
                    neg_score REAL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_topic ON posts(topic)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_collected ON posts(collected_at)")

    def insert_records(self, records: List[Dict]) -> int:
        if not records:
            return 0
        inserted = 0
        with self._get_conn() as conn:
            for r in records:
                try:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO posts (
                            topic, source_type, source_name, title, text_clean,
                            url, published_at, collected_at, sentiment_label,
                            compound_score, pos_score, neu_score, neg_score
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["topic"],
                            r["source_type"],
                            r["source_name"],
                            r["title"],
                            r["text_clean"],
                            r["url"],
                            r["published_at"],
                            r.get("collected_at", datetime.now(timezone.utc).isoformat()),
                            r["sentiment_label"],
                            r["compound_score"],
                            r["pos_score"],
                            r["neu_score"],
                            r["neg_score"],
                        ),
                    )
                    if cur.rowcount > 0:
                        inserted += 1
                except sqlite3.Error:
                    continue
        return inserted

    def fetch_by_topic(self, topic: str, limit: int = 500) -> pd.DataFrame:
        with self._get_conn() as conn:
            query = """
                SELECT * FROM posts
                WHERE LOWER(topic) = LOWER(?)
                ORDER BY published_at DESC
                LIMIT ?
            """
            df = pd.read_sql_query(query, conn, params=(topic.strip(), limit))
        return df

    def clear_topic(self, topic: str):
        with self._get_conn() as conn:
            conn.execute("DELETE FROM posts WHERE LOWER(topic) = LOWER(?)", (topic.strip(),))
```[cite: 7]

---

### 3. `src/sentiment.py`

```python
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

---

### GitHub par Kaise Paste Karein

<Sequence>
  <Step title="Teeno files ko GitHub mein kholein">
    GitHub repo mein `app.py`, `src/database.py`, aur `src/sentiment.py` par jaayein[cite: 1, 3, 5, 7].
  </Step>
  <Step title="Edit icon (Pencil) se code paste karein">
    Har file mein upar right side ke **Pencil** icon par click karein, jo bhi purana/blank content ho use hataayein, aur upar diya gaya code paste kar dein.
  </Step>
  <Step title="Commit changes dabayein">
    Har file ke liye **Commit changes** par click karein (`src/collector.py` bhi update kar chuke hon toh sab set hai)[cite: 6].
  </Step>
  <Step title="Streamlit Cloud logs check karein">
    Commits save hote hi Streamlit Cloud automatically app rebuild/restart karega[cite: 2]. Kuch der mein app live ho jaayega—agar koi naya error aaye toh bhej dena.
  </Step>
</Sequence>
