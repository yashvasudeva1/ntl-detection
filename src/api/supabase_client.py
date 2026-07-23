"""
supabase_client.py - Supabase DB integration for TPDDL NTL Detection backend.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from supabase import Client, create_client
    HAS_SUPABASE_LIB = True
except ImportError:
    HAS_SUPABASE_LIB = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LOCAL_DB_PATH: Path = PROJECT_ROOT / "src" / "supabase_local_fallback.db"


class SupabaseService:
    """Service to handle Supabase DB connections, user verification, and audit logging."""

    def __init__(self):
        self.url: Optional[str] = os.getenv("SUPABASE_URL")
        self.key: Optional[str] = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_ANON_KEY")
        self.client: Optional[Client] = None
        self.is_connected: bool = False

        if HAS_SUPABASE_LIB and self.url and self.key:
            try:
                self.client = create_client(self.url, self.key)
                self.is_connected = True
                logger.info("Successfully initialized Supabase DB client.")
            except Exception as exc:
                logger.warning(f"Failed to connect to Supabase: {exc}. Falling back to local audit DB.")
                self.is_connected = False
        else:
            logger.info("Supabase URL/KEY not provided in environment. Using local DB fallback mode.")
            self._init_local_db()

    def _init_local_db(self):
        """Initialize local SQLite DB simulating Supabase tables if live Supabase is offline."""
        try:
            conn = sqlite3.connect(LOCAL_DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS auth_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT,
                    status TEXT,
                    reason TEXT,
                    created_at TIMESTAMP
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS inference_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT,
                    inference_type TEXT,
                    record_count INTEGER,
                    flagged_count INTEGER,
                    created_at TIMESTAMP
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error initializing local DB fallback: {e}")

    def log_auth_attempt(self, email: str, status: str, reason: str = "") -> None:
        """Record login attempt in Supabase auth_audit_logs table (or local DB)."""
        now_str = datetime.utcnow().isoformat()
        
        if self.is_connected and self.client:
            try:
                self.client.table("auth_audit_logs").insert({
                    "email": email,
                    "status": status,
                    "reason": reason,
                    "created_at": now_str,
                }).execute()
                return
            except Exception as e:
                logger.warning(f"Supabase insert failed: {e}. Writing to local audit log.")

        # Fallback to local DB
        try:
            conn = sqlite3.connect(LOCAL_DB_PATH)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO auth_audit_logs (email, status, reason, created_at) VALUES (?, ?, ?, ?)",
                (email, status, reason, now_str),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to write to local DB: {e}")

    def log_inference_activity(self, email: str, inference_type: str, record_count: int, flagged_count: int) -> None:
        """Record inference run event in Supabase inference_logs table."""
        now_str = datetime.utcnow().isoformat()

        if self.is_connected and self.client:
            try:
                self.client.table("inference_logs").insert({
                    "email": email,
                    "inference_type": inference_type,
                    "record_count": record_count,
                    "flagged_count": flagged_count,
                    "created_at": now_str,
                }).execute()
                return
            except Exception as e:
                logger.warning(f"Supabase inference log failed: {e}")

        try:
            conn = sqlite3.connect(LOCAL_DB_PATH)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO inference_logs (email, inference_type, record_count, flagged_count, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, inference_type, record_count, flagged_count, now_str),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to write inference log: {e}")


# Singleton instance
supabase_service = SupabaseService()
