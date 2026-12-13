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

# --- CREATED BY & LINKEDIN FOOTER ---
st.sidebar.divider()
st.sidebar.markdown(
    """
    <div style="text-align: center; font-size: 13px; color: #94A3B8;">
        Created by <b>Shubham Gunjal</b><br>
        <a href="https://www.linkedin.com/in/shubham-gunjal-561430324" target="_blank" style="color: #0A66C2; font-weight: 600; text-decoration: none;">
            🔗 Connect on LinkedIn
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()
st.markdown(
    """
    <div style="text-align: center; padding: 10px; font-size: 14px; color: #94A3B8;">
        Created by <b style="color: #FAFAFA;">Shubham Gunjal</b> • 
        <a href="https://www.linkedin.com/in/shubham-gunjal-561430324" target="_blank" style="color: #FF6B35; text-decoration: none;">
            LinkedIn Profile
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)
