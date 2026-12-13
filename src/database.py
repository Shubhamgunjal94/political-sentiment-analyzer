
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
