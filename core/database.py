import os
import sqlite3
import uuid
import datetime
from typing import List, Dict, Any

import numpy as np


class SpeakerDatabase:
    """SQLite-backed storage for speaker profiles and embeddings."""

    def __init__(self, db_path: str = "voiceprint.db") -> None:
        if not os.path.isabs(db_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(base_dir)
            db_path = os.path.join(project_root, db_path)

        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.create_table()

    def create_table(self) -> None:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                id TEXT PRIMARY KEY,
                name TEXT,
                embedding BLOB,
                created_at TEXT,
                last_seen TEXT,
                sample_count INTEGER
            )
        """
        )
        self.conn.commit()

    def get_all_profiles(self) -> List[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT id, name, embedding, sample_count FROM speakers")
        rows = cursor.fetchall()
        profiles = []
        for row in rows:
            profiles.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "embedding": np.frombuffer(row[2], dtype=np.float32),
                    "sample_count": row[3],
                }
            )
        return profiles

    def add_profile(self, name: str, embedding: np.ndarray):
        uid = str(uuid.uuid4())
        now = datetime.datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO speakers VALUES (?, ?, ?, ?, ?, ?)",
            (uid, name, embedding.tobytes(), now, now, 1),
        )
        self.conn.commit()
        return uid, name

    def update_profile_stats(self, uid: str) -> None:
        now = datetime.datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE speakers SET last_seen = ?, sample_count = sample_count + 1 WHERE id = ?",
            (now, uid),
        )
        self.conn.commit()

    def rename_profile(self, uid: str, new_name: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute(
            "UPDATE speakers SET name = ? WHERE id = ?", (new_name, uid)
        )
        self.conn.commit()
        return True

    def merge_profiles(self, source_uid: str, target_uid: str) -> bool:
        cursor = self.conn.cursor()

        cursor.execute(
            "SELECT embedding, sample_count FROM speakers WHERE id = ?",
            (source_uid,),
        )
        source_row = cursor.fetchone()
        if not source_row:
            return False

        cursor.execute(
            "SELECT embedding, sample_count FROM speakers WHERE id = ?",
            (target_uid,),
        )
        target_row = cursor.fetchone()
        if not target_row:
            return False

        source_emb = np.frombuffer(source_row[0], dtype=np.float32)
        source_count = source_row[1]
        target_emb = np.frombuffer(target_row[0], dtype=np.float32)
        target_count = target_row[1]

        total_count = source_count + target_count
        merged_emb = (source_emb * source_count + target_emb * target_count) / total_count

        now = datetime.datetime.now().isoformat()
        cursor.execute(
            "UPDATE speakers SET embedding = ?, sample_count = ?, last_seen = ? WHERE id = ?",
            (merged_emb.tobytes(), total_count, now, target_uid),
        )
        cursor.execute("DELETE FROM speakers WHERE id = ?", (source_uid,))
        self.conn.commit()
        return True

    def delete_profile(self, uid: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM speakers WHERE id = ?", (uid,))
        self.conn.commit()
        return True

