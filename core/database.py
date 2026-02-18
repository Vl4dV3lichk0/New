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
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY,
                speaker_id TEXT,
                path TEXT,
                created_at TEXT,
                duration REAL,
                source TEXT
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

    def merge_profiles(
        self,
        source_uid: str,
        target_uid: str,
        new_name: str | None = None,
    ) -> bool:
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
        final_name = new_name if new_name is not None else None
        if final_name is None:
            # keep existing target name
            cursor.execute(
                "SELECT name FROM speakers WHERE id = ?",
                (target_uid,),
            )
            name_row = cursor.fetchone()
            final_name = name_row[0] if name_row else None

        cursor.execute(
            "UPDATE speakers SET embedding = ?, sample_count = ?, last_seen = ?, name = COALESCE(?, name) WHERE id = ?",
            (merged_emb.tobytes(), total_count, now, final_name, target_uid),
        )
        # move samples from source to target
        cursor.execute(
            "UPDATE samples SET speaker_id = ? WHERE speaker_id = ?",
            (target_uid, source_uid),
        )
        cursor.execute("DELETE FROM speakers WHERE id = ?", (source_uid,))
        self.conn.commit()
        return True

    def delete_profile(self, uid: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM speakers WHERE id = ?", (uid,))
        cursor.execute("DELETE FROM samples WHERE speaker_id = ?", (uid,))
        self.conn.commit()
        return True

    def get_profile(self, uid: str) -> Dict[str, Any] | None:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT id, name, created_at, last_seen, sample_count FROM speakers WHERE id = ?",
            (uid,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "name": row[1],
            "created_at": row[2],
            "last_seen": row[3],
            "sample_count": row[4],
        }

    def add_sample(
        self,
        speaker_id: str,
        path: str,
        duration: float,
        source: str,
    ) -> str:
        uid = str(uuid.uuid4())
        now = datetime.datetime.now().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?)",
            (uid, speaker_id, path, now, float(duration), source),
        )
        self.conn.commit()
        return uid

    def get_samples_for_speaker(self, speaker_id: str) -> List[Dict[str, Any]]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT id, path, created_at, duration, source FROM samples WHERE speaker_id = ? ORDER BY created_at DESC",
            (speaker_id,),
        )
        rows = cursor.fetchall()
        samples: List[Dict[str, Any]] = []
        for row in rows:
            samples.append(
                {
                    "id": row[0],
                    "path": row[1],
                    "created_at": row[2],
                    "duration": row[3],
                    "source": row[4],
                }
            )
        return samples

