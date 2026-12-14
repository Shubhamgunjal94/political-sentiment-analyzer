import time
from datetime import datetime
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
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

LINKEDIN_URL = "https://www.linkedin.com/in/shubham-gunjal-561430324"
CREATOR_NAME = "Shubham Gunjal"


def fallback_emotion(text: str, sentiment_label: str) -> str:
    lower = (text or "").lower()
    if any(w in lower for w in ["scam", "ghotala", "corruption", "protest", "anger", "outrage", "backlash", "आंदोलन", "मोर्चा", "भ्रष्टाचार", "घोटाला", "निषेध"]):
        return "Anger / Protest"
    if any(w in lower for w in ["controversy", "vivad", "allegations", "debate", "opposition", "clash", "विवाद", "आरोप", "टीका", "विरोध"]):
        return "Controversy / Debate"
    if sentiment_label == "Positive":
        return "Support / Optimism"
    if sentiment_label == "Negative":
        return "Concern / Risk"
    return "Neutral / Factual"


def fallback_theme(text: str) -> str:
    lower = (text or "").lower()
    if any(w in lower for w in ["economy", "jobs", "unemployment", "inflation", "budget", "tax", "gdp", "अर्थव्यवस्था", "रोजगार", "बेरोजगारी", "महंगाई", "महागाई", "बजट", "अर्थसंकल्प"]):
        return "Economy & Jobs"
    if any(w in lower for w in ["court", "parliament", "bill", "corruption", "scam", "policy", "reform", "भ्रष्टाचार", "घोटाला", "सरकार", "संसद", "निवडणूक", "चुनाव"]):
        return "Governance & Integrity"
    if any(w in lower for w in ["road", "metro", "rail", "welfare", "yojana", "vikas", "development", "विकास", "योजना", "मेट्रो", "रस्ते", "सड़क"]):
        return "Infrastructure & Welfare"
    if any(w in lower for w in ["health", "hospital", "education", "school", "university", "exam", "शिक्षा", "शिक्षण", "आरोग्य", "स्वास्थ्य", "अस्पताल", "रुग्णालय"]):
        return "Healthcare & Education"
    if any(w in lower for w in ["security", "defense", "border", "police", "foreign", "diplomacy", "सुरक्षा", "पोलीस", "पुलिस", "सीमा"]):
        return "Security & Foreign Policy"
    return "General Politics"


def safe_emotion(text: str, sentiment_label: str) -> str:
    fn = getattr(engine, "detect_emotion", None)
    if callable(fn):
        return fn(text, sentiment_label)
    return fallback_emotion(text, sentiment_label)


def safe_theme(text: str) -> str:
    fn = getattr(engine, "detect_policy_theme", None)
    if callable(fn):
        return fn(text)
    return fallback_theme(text)


def safe_extract_keywords(
    df_in: pd.DataFrame,
    sentiment_filter: str = "All",
    top_n: int = 10,
    ngram_tuple: tuple = (1, 2),
) -> pd.DataFrame:
    if isinstance(ngram_tuple, list) and len(ngram_tuple) == 2:
        ngram_tuple = (int(ngram_tuple[0]), int(ngram_tuple[1]))
    elif not isinstance(ngram_tuple, tuple) or len(ngram_tuple) != 2:
        ngram_tuple = (1, 2)

    try:
        fn = getattr(engine, "extract_top_keywords", None)
        if callable(fn):
            res = fn(df_in, sentiment_filter=sentiment_filter, top_n=top_n, ngram_range=ngram_tuple)
            if isinstance(res, pd.DataFrame):
                return res
    except TypeError:
        pass

    if df_in is None or df_in.empty:
        return pd.DataFrame(columns=["keyword", "score"])
    subset = (
        df_in
        if not sentiment_filter or sentiment_filter == "All"
        else df_in[df_in["sentiment_label"] == sentiment_filter]
    )
    if len(subset) < 2:
        return pd.DataFrame(columns=["keyword", "score"])

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_tuple,
        max_features=250,
        token_pattern=r"(?u)\b(?:[a-zA-Z]{3,}|[\u0900-\u097F]{2,})\b",
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(subset["title"].fillna(""))
        mean_scores = tfidf_matrix.mean(axis=0).A1
        terms = vectorizer.get_feature_names_out()
        return pd.DataFrame({"keyword": terms, "score": mean_scores}).sort_values("score", ascending=False).head(top_n)
    except ValueError:
        return pd.DataFrame(columns=["keyword", "score"])


def run_ingestion(target_topic: str, region_code: str, limit_per_source: int):
    with st.spinner(f"Fetching live news & social posts for '{target_topic}' ({region_code})..."):
        raw_records = collect_live_data(topic=target_topic, region=region_code, max_per_source=limit_per_source)
        scored_records = engine.enrich_records(raw_records)
        added = db.insert_records(scored_records)
    return len(raw_records), added


def prepare_df(raw_df: pd.DataFrame, source_choice: str) -> pd.DataFrame:
    df = raw_df if source_choice == "All Sources" else raw_df[raw_df["source_type"] == source_choice]
    df = df.copy()
    df["published_dt"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

    if "emotion_label" not in df.columns or df["emotion_label"].isna().all():
        df["emotion_label"] = [
            safe_emotion(
                (r.get("text_clean") if pd.notna(r.get("text_clean")) else "")
                or (r.get("title") if pd.notna(r.get("title")) else ""),
                r.get("sentiment_label", "Neutral"),
            )
            for _, r in df.iterrows()
        ]

    if "policy_theme" not in df.columns or df["policy_theme"].isna().all():
        df["policy_theme"] = [
            safe_theme(
                (r.get("text_clean") if pd.notna(r.get("text_clean")) else "")
                or (r.get("title") if pd.notna(r.get("title")) else "")
            )
            for _, r in df.iterrows()
        ]
    return df


# --- SIDEBAR CONTROLS ---
st.sidebar.title("🗳️ Live Control Panel")
st.sidebar.markdown("Monitor English, Hindi & Marathi political news, emotions, themes & trends.")

region_options = [
    "IN (English)",
    "IN (Hindi - हिंदी)",
    "IN (Marathi - मराठी)",
    "US (English)",
]
region = st.sidebar.selectbox("News Region & Language", region_options, index=0)

if region == "IN (Hindi - हिंदी)":
    preset_topics = [
        "भारतीय राजनीति",
        "केंद्रीय बजट",
        "महाराष्ट्र राजनीति",
        "रोजगार और महंगाई",
        "Custom Topic...",
    ]
elif region == "IN (Marathi - मराठी)":
    preset_topics = [
        "महाराष्ट्र राजकारण",
        "पुणे विकास",
        "मुंबई महापालिका",
        "शेतकरी योजना",
        "Custom Topic...",
    ]
else:
    preset_topics = [
        "Indian Elections",
        "Union Budget India",
        "Maharashtra Politics",
        "One Nation One Election",
        "Custom Topic...",
    ]

selected_preset = st.sidebar.selectbox("Primary Political Topic", preset_topics)

if selected_preset == "Custom Topic...":
    topic = st.sidebar.text_input("Enter Topic (English / हिंदी / मराठी)", value="Maharashtra Politics")
else:
    topic = selected_preset

compare_mode = st.sidebar.toggle("⚔️ Head-to-Head Comparison Mode", value=False)
compare_topic = ""
if compare_mode:
    compare_topic = st.sidebar.text_input("Compare Against Topic / Leader / Party", value="Opposition Policy India")

max_items = st.sidebar.slider("Max Posts per Source", min_value=10, max_value=50, value=30, step=5)

col_btn1, col_btn2 = st.sidebar.columns(2)
fetch_clicked = col_btn1.button("🔄 Fetch Live", width="stretch", type="primary")
clear_clicked = col_btn2.button("🗑️ Reset Topic", width="stretch")

auto_refresh = st.sidebar.toggle("Auto-Refresh Stream (60s)", value=False)

st.sidebar.divider()
st.sidebar.subheader("🧪 Live Multilingual Text Tester")
sample_text = st.sidebar.text_area(
    "Test any English, Hindi, or Marathi statement:",
    placeholder="e.g., महाराष्ट्रात नवीन मेट्रो आणि विकास योजनेला मोठे समर्थन / New reform boosts jobs.",
    height=85,
)
if st.sidebar.button("Analyze Text", width="stretch") and sample_text.strip():
    res = engine.predict_single(sample_text.strip())
    badge_color = COLOR_MAP[res["sentiment_label"]]
    emo_out = res.get("emotion_label") or safe_emotion(sample_text.strip(), res["sentiment_label"])
    theme_out = res.get("policy_theme") or safe_theme(sample_text.strip())
    st.sidebar.markdown(
        f"**Sentiment:** <span style='color:{badge_color};font-weight:700'>{res['sentiment_label']}</span> "
        f"(Compound: `{res['compound_score']}`)",
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"Emotion: {emo_out} | Theme: {theme_out}")

if clear_clicked and topic.strip():
    db.clear_topic(topic)
    st.sidebar.success(f"Cleared stored records for '{topic}'.")

# --- INGESTION ---
existing_df = db.fetch_by_topic(topic)
if fetch_clicked or existing_df.empty:
    fetched_count, inserted_count = run_ingestion(topic, region, max_items)
    existing_df = db.fetch_by_topic(topic)
    if fetch_clicked:
        st.toast(f"Fetched {fetched_count} items ({inserted_count} new added).", icon="✅")

# --- HEADER ---
st.title("📊 Real-Time Political Sentiment Analyzer")
st.caption(f"Primary Topic: **{topic}** | Feed: **{region}** | Updated: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")

if existing_df.empty:
    st.warning("No live articles or posts found for this query right now. Try another keyword or click 'Fetch Live'.")
    st.stop()

source_options = ["All Sources"] + sorted(existing_df["source_type"].unique().tolist())
selected_source = st.radio("Filter Feed Source:", source_options, horizontal=True)
df = prepare_df(existing_df, selected_source)

# --- SPIKE / ANOMALY ALERT BANNER ---
neg_ratio = (df["sentiment_label"] == "Negative").mean()
pos_ratio = (df["sentiment_label"] == "Positive").mean()
avg_compound = df["compound_score"].mean()

if neg_ratio >= 0.45:
    st.error(
        f"⚠️ **High Negative Sentiment Alert:** {neg_ratio*100:.1f}% of tracked posts for **{topic}** are Negative "
        f"(Net Sentiment Index: `{avg_compound:+.3f}`)."
    )
elif pos_ratio >= 0.45:
    st.success(
        f"📈 **Positive Momentum Detected:** {pos_ratio*100:.1f}% of tracked posts for **{topic}** are Positive "
        f"(Net Sentiment Index: `{avg_compound:+.3f}`)."
    )

# --- KPI ROW ---
total_posts = len(df)
pos_pct = pos_ratio * 100
neu_pct = (df["sentiment_label"] == "Neutral").mean() * 100
neg_pct = neg_ratio * 100
top_theme = df["policy_theme"].mode()[0] if not df["policy_theme"].empty else "General Politics"

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Tracked Posts", f"{total_posts}")
k2.metric("Positive Share", f"{pos_pct:.1f}%")
k3.metric("Neutral Share", f"{neu_pct:.1f}%")
k4.metric("Negative Share", f"{neg_pct:.1f}%")
k5.metric("Net Sentiment", f"{avg_compound:+.3f}")
k6.metric("Top Policy Theme", top_theme)

st.divider()

# --- HEAD-TO-HEAD COMPARISON SECTION ---
if compare_mode and compare_topic.strip():
    comp_existing = db.fetch_by_topic(compare_topic.strip())
    if fetch_clicked or comp_existing.empty:
        run_ingestion(compare_topic.strip(), region, max_items)
        comp_existing = db.fetch_by_topic(compare_topic.strip())

    if not comp_existing.empty:
        comp_df = prepare_df(comp_existing, selected_source)
        st.subheader(f"⚔️ Head-to-Head: {topic} vs. {compare_topic.strip()}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{topic} Net Index", f"{df['compound_score'].mean():+.3f}", f"{len(df)} posts")
        m2.metric(
            f"{compare_topic.strip()} Net Index",
            f"{comp_df['compound_score'].mean():+.3f}",
            f"{len(comp_df)} posts",
        )
        m3.metric(f"{topic} Positive %", f"{(df['sentiment_label'] == 'Positive').mean()*100:.1f}%")
        m4.metric(
            f"{compare_topic.strip()} Positive %",
            f"{(comp_df['sentiment_label'] == 'Positive').mean()*100:.1f}%",
        )

        combined_comp = pd.concat(
            [
                df.assign(Entity=topic),
                comp_df.assign(Entity=compare_topic.strip()),
            ],
            ignore_index=True,
        )
        comp_summary = (
            combined_comp.groupby(["Entity", "sentiment_label"])
            .size()
            .reset_index(name="Count")
        )
        fig_h2h = px.bar(
            comp_summary,
            x="Entity",
            y="Count",
            color="sentiment_label",
            barmode="group",
            color_discrete_map=COLOR_MAP,
            labels={"Count": "Post Volume", "sentiment_label": "Sentiment"},
        )
        fig_h2h.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=340)
        st.plotly_chart(fig_h2h, width="stretch")
        st.divider()

# --- CHARTS ROW 1: SENTIMENT & EMOTION ---
c1, c2, c3 = st.columns([1, 1.1, 1.1])

with c1:
    st.subheader("Sentiment Split")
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
    fig_pie.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=330)
    st.plotly_chart(fig_pie, width="stretch")

with c2:
    st.subheader("Public Emotion Breakdown")
    emo_df = df["emotion_label"].value_counts().reset_index()
    emo_df.columns = ["Emotion", "Count"]
    fig_emo = px.bar(
        emo_df.sort_values("Count", ascending=True),
        x="Count",
        y="Emotion",
        orientation="h",
        color="Emotion",
        labels={"Count": "Posts", "Emotion": ""},
    )
    fig_emo.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10), height=330)
    st.plotly_chart(fig_emo, width="stretch")

with c3:
    st.subheader("Policy & Issue Themes")
    theme_df = (
        df.groupby(["policy_theme", "sentiment_label"])
        .size()
        .reset_index(name="Count")
    )
    fig_theme = px.bar(
        theme_df,
        x="Count",
        y="policy_theme",
        color="sentiment_label",
        orientation="h",
        barmode="stack",
        color_discrete_map=COLOR_MAP,
        labels={"policy_theme": "", "Count": "Posts", "sentiment_label": "Sentiment"},
    )
    fig_theme.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=330)
    st.plotly_chart(fig_theme, width="stretch")

# --- CHARTS ROW 2: TIME SERIES & KEYWORDS/N-GRAMS ---
c4, c5 = st.columns([1.4, 1])

with c4:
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
        fig_line.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=340)
        st.plotly_chart(fig_line, width="stretch")
    else:
        st.info("Not enough timestamped posts for trend plotting.")

with c5:
    st.subheader("Top TF-IDF Political Terms & Phrases")
    f_col1, f_col2 = st.columns(2)
    kw_filter = f_col1.selectbox("Sentiment:", ["All", "Positive", "Negative", "Neutral"])
    ngram_choice = f_col2.selectbox("N-Gram:", ["Unigrams & Bigrams", "Bigrams Only"])
    ngram_tuple = (2, 2) if ngram_choice == "Bigrams Only" else (1, 2)

    kw_df = safe_extract_keywords(df, sentiment_filter=kw_filter, top_n=10, ngram_tuple=ngram_tuple)
    if not kw_df.empty:
        fig_kw = px.bar(
            kw_df.sort_values("score", ascending=True),
            x="score",
            y="keyword",
            orientation="h",
            labels={"score": "TF-IDF Weight", "keyword": ""},
            color_discrete_sequence=["#FF6B35"],
        )
        fig_kw.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=285)
        st.plotly_chart(fig_kw, width="stretch")
    else:
        st.info("Collect more posts to extract TF-IDF phrases.")

st.divider()

# --- LIVE FEED TABLE & EXPORT ---
top_bar_l, top_bar_r = st.columns([3, 1])
top_bar_l.subheader("📰 Live Collected Headlines & Posts")

sentiment_filter_table = st.multiselect(
    "Filter feed by Sentiment:",
    options=["Positive", "Neutral", "Negative"],
    default=["Positive", "Neutral", "Negative"],
)

filtered_feed = df[df["sentiment_label"].isin(sentiment_filter_table)][
    [
        "published_at",
        "source_type",
        "source_name",
        "policy_theme",
        "emotion_label",
        "sentiment_label",
        "compound_score",
        "title",
        "url",
    ]
].head(75)

csv_bytes = filtered_feed.to_csv(index=False).encode("utf-8")
top_bar_r.download_button(
    label="⬇️ Export CSV",
    data=csv_bytes,
    file_name=f"{topic.lower().replace(' ', '_')}_sentiment.csv",
    mime="text/csv",
    width="stretch",
)

st.dataframe(
    filtered_feed,
    width="stretch",
    hide_index=True,
    column_config={
        "url": st.column_config.LinkColumn("Source Link", display_text="Open"),
        "compound_score": st.column_config.NumberColumn("Score", format="%.3f"),
        "published_at": "Published (UTC)",
        "source_type": "Channel",
        "source_name": "Publisher / Subreddit",
        "policy_theme": "Policy Theme",
        "emotion_label": "Emotion",
        "sentiment_label": "Sentiment",
        "title": "Headline / Post",
    },
)

# --- CREATED BY & LINKEDIN FOOTER ---
st.sidebar.divider()
st.sidebar.markdown(
    f"""
    <div style="text-align: center; font-size: 13px; color: #94A3B8;">
        Created by <b>{CREATOR_NAME}</b><br>
        <a href="{LINKEDIN_URL}" target="_blank" style="color: #0A66C2; font-weight: 600; text-decoration: none;">
            🔗 Connect on LinkedIn
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()
st.markdown(
    f"""
    <div style="text-align: center; padding: 10px; font-size: 14px; color: #94A3B8;">
        Created by <b style="color: #FAFAFA;">{CREATOR_NAME}</b> • 
        <a href="{LINKEDIN_URL}" target="_blank" style="color: #FF6B35; text-decoration: none;">
            LinkedIn Profile
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)

if auto_refresh:
    time.sleep(60)
    run_ingestion(topic, region, max_items)
    st.rerun()
