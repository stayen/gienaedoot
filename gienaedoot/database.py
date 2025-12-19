"""
Database module for storing training data and statistics.

Uses SQLite for per-user token statistics and message tracking.
"""

import os
import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from contextlib import contextmanager


class Database:
    """
    SQLite database handler for gienaedoot.
    
    Stores per-user token statistics, message hashes, and classification history.
    """
    
    DEFAULT_DB_PATH = "~/.gienaedoot/gienaedoot.db"
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file (uses default if None)
        """
        if db_path is None:
            db_path = os.path.expanduser(self.DEFAULT_DB_PATH)
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._connection: Optional[sqlite3.Connection] = None
        self._init_schema()
    
    @contextmanager
    def _get_connection(self):
        """Get database connection with proper handling."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def _init_schema(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Categories table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    is_exclusive BOOLEAN DEFAULT FALSE
                )
            """)
            
            # Ensure spam and ham exist as mutually exclusive
            cursor.execute("""
                INSERT OR IGNORE INTO categories (name, is_exclusive) 
                VALUES ('spam', TRUE), ('ham', TRUE)
            """)
            
            # Token statistics per user per category
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS token_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    category_id INTEGER NOT NULL,
                    token TEXT NOT NULL,
                    count INTEGER DEFAULT 1,
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    FOREIGN KEY (category_id) REFERENCES categories(id),
                    UNIQUE (user_id, category_id, token)
                )
            """)
            
            # Message count per user per category
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS message_counts (
                    user_id INTEGER NOT NULL,
                    category_id INTEGER NOT NULL,
                    count INTEGER DEFAULT 0,
                    PRIMARY KEY (user_id, category_id),
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    FOREIGN KEY (category_id) REFERENCES categories(id)
                )
            """)
            
            # Processed messages (for deduplication and training)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hash TEXT UNIQUE NOT NULL,
                    user_id INTEGER NOT NULL,
                    categories TEXT NOT NULL,
                    processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_trained BOOLEAN DEFAULT FALSE,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            """)
            
            # Classification history for statistics
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS classification_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    message_hash TEXT NOT NULL,
                    categories TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    classified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_training BOOLEAN DEFAULT FALSE,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            """)
            
            # Create indexes
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_token_stats_lookup 
                ON token_stats(user_id, token)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_hash 
                ON messages(hash)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_classification_log_date 
                ON classification_log(classified_at)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_date 
                ON messages(processed_at)
            """)
    
    def get_or_create_user(self, email: str) -> int:
        """
        Get user ID or create new user.
        
        Args:
            email: User email address (normalized to lowercase)
        
        Returns:
            User ID
        """
        email = email.lower()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
            row = cursor.fetchone()
            
            if row:
                return row["id"]
            
            cursor.execute("INSERT INTO users (email) VALUES (?)", (email,))
            return cursor.lastrowid
    
    def get_or_create_category(self, name: str, is_exclusive: bool = False) -> int:
        """
        Get category ID or create new category.
        
        Args:
            name: Category name (normalized to lowercase)
            is_exclusive: Whether this category is mutually exclusive with others
        
        Returns:
            Category ID
        """
        name = name.lower()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT id FROM categories WHERE name = ?", (name,))
            row = cursor.fetchone()
            
            if row:
                return row["id"]
            
            cursor.execute(
                "INSERT INTO categories (name, is_exclusive) VALUES (?, ?)",
                (name, is_exclusive)
            )
            return cursor.lastrowid
    
    def is_category_exclusive(self, category_name: str) -> bool:
        """Check if a category is mutually exclusive."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT is_exclusive FROM categories WHERE name = ?",
                (category_name.lower(),)
            )
            row = cursor.fetchone()
            return bool(row and row["is_exclusive"])
    
    def get_message_by_hash(self, msg_hash: str) -> Optional[Dict[str, Any]]:
        """
        Get message info by hash.
        
        Args:
            msg_hash: Message hash
        
        Returns:
            Message info dict or None
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages WHERE hash = ?",
                (msg_hash,)
            )
            row = cursor.fetchone()
            if row:
                return dict(row)
            return None
    
    def store_message(
        self,
        msg_hash: str,
        user_id: int,
        categories: List[str],
        is_trained: bool = False
    ) -> None:
        """
        Store processed message.
        
        Args:
            msg_hash: Message hash
            user_id: User ID
            categories: List of assigned categories
            is_trained: Whether this was a training operation
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO messages 
                (hash, user_id, categories, is_trained, processed_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (msg_hash, user_id, json.dumps(categories), is_trained))
    
    def update_token_stats(
        self,
        user_id: int,
        category_id: int,
        tokens: List[str],
        increment: int = 1
    ) -> None:
        """
        Update token statistics for training.
        
        Args:
            user_id: User ID
            category_id: Category ID
            tokens: List of tokens
            increment: Count increment (negative for untraining)
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            for token in tokens:
                cursor.execute("""
                    INSERT INTO token_stats (user_id, category_id, token, count)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id, category_id, token)
                    DO UPDATE SET count = count + ?
                """, (user_id, category_id, token, increment, increment))
            
            # Clean up zero or negative counts
            cursor.execute("""
                DELETE FROM token_stats 
                WHERE user_id = ? AND category_id = ? AND count <= 0
            """, (user_id, category_id))
    
    def update_message_count(
        self,
        user_id: int,
        category_id: int,
        increment: int = 1
    ) -> None:
        """
        Update message count for a category.
        
        Args:
            user_id: User ID
            category_id: Category ID
            increment: Count increment
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO message_counts (user_id, category_id, count)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, category_id)
                DO UPDATE SET count = count + ?
            """, (user_id, category_id, increment, increment))
    
    def get_token_stats(
        self,
        user_id: int,
        tokens: List[str]
    ) -> Dict[str, Dict[str, int]]:
        """
        Get token statistics for classification.
        
        Args:
            user_id: User ID
            tokens: List of tokens to look up
        
        Returns:
            Dict mapping token -> {category_name: count}
        """
        if not tokens:
            return {}
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            placeholders = ",".join("?" * len(tokens))
            cursor.execute(f"""
                SELECT ts.token, c.name as category, ts.count
                FROM token_stats ts
                JOIN categories c ON ts.category_id = c.id
                WHERE ts.user_id = ? AND ts.token IN ({placeholders})
            """, [user_id] + tokens)
            
            result: Dict[str, Dict[str, int]] = {}
            for row in cursor.fetchall():
                token = row["token"]
                if token not in result:
                    result[token] = {}
                result[token][row["category"]] = row["count"]
            
            return result
    
    def get_message_counts(self, user_id: int) -> Dict[str, int]:
        """
        Get total message counts per category for a user.
        
        Args:
            user_id: User ID
        
        Returns:
            Dict mapping category_name -> count
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.name, mc.count
                FROM message_counts mc
                JOIN categories c ON mc.category_id = c.id
                WHERE mc.user_id = ?
            """, (user_id,))
            
            return {row["name"]: row["count"] for row in cursor.fetchall()}
    
    def get_all_categories(self) -> List[Dict[str, Any]]:
        """Get all categories."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM categories")
            return [dict(row) for row in cursor.fetchall()]
    
    def log_classification(
        self,
        user_id: int,
        msg_hash: str,
        categories: List[str],
        confidence: Dict[str, float],
        is_training: bool = False
    ) -> None:
        """
        Log a classification for statistics.
        
        Args:
            user_id: User ID
            msg_hash: Message hash
            categories: Assigned categories
            confidence: Confidence scores per category
            is_training: Whether this was a training operation
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO classification_log 
                (user_id, message_hash, categories, confidence, is_training)
                VALUES (?, ?, ?, ?, ?)
            """, (
                user_id,
                msg_hash,
                json.dumps(categories),
                json.dumps(confidence),
                is_training
            ))
    
    def expire_old_messages(
        self,
        days: int,
        user_email: Optional[str] = None
    ) -> int:
        """
        Expire old training data.
        
        Args:
            days: Number of days to keep
            user_email: Optional user email to limit expiration
        
        Returns:
            Number of expired messages
        """
        cutoff = datetime.now() - timedelta(days=days)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if user_email:
                user_id = self.get_or_create_user(user_email)
                cursor.execute("""
                    DELETE FROM messages 
                    WHERE processed_at < ? AND user_id = ?
                """, (cutoff, user_id))
            else:
                cursor.execute("""
                    DELETE FROM messages WHERE processed_at < ?
                """, (cutoff,))
            
            return cursor.rowcount
    
    def get_statistics(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        user_email: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get classification statistics.
        
        Args:
            start_date: Start of date range (default: 7 days ago)
            end_date: End of date range (default: now)
            user_email: Optional user email to filter
        
        Returns:
            Statistics dictionary
        """
        if start_date is None:
            start_date = datetime.now() - timedelta(days=7)
        if end_date is None:
            end_date = datetime.now()
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Get per-user statistics
            user_filter = ""
            params: List[Any] = [start_date, end_date]
            
            if user_email:
                user_id = self.get_or_create_user(user_email)
                user_filter = "AND cl.user_id = ?"
                params.append(user_id)
            
            # Get classification counts
            cursor.execute(f"""
                SELECT u.email, cl.categories, cl.is_training, COUNT(*) as count
                FROM classification_log cl
                JOIN users u ON cl.user_id = u.id
                WHERE cl.classified_at BETWEEN ? AND ? {user_filter}
                GROUP BY u.email, cl.categories, cl.is_training
            """, params)
            
            stats: Dict[str, Any] = {
                "date_range": {
                    "start": start_date.isoformat(),
                    "end": end_date.isoformat()
                },
                "per_user": {},
                "totals": {
                    "classifications": {},
                    "training_overrides": 0
                }
            }
            
            for row in cursor.fetchall():
                email = row["email"]
                categories = json.loads(row["categories"])
                is_training = row["is_training"]
                count = row["count"]
                
                if email not in stats["per_user"]:
                    stats["per_user"][email] = {
                        "classifications": {},
                        "training_overrides": 0
                    }
                
                if is_training:
                    stats["per_user"][email]["training_overrides"] += count
                    stats["totals"]["training_overrides"] += count
                else:
                    for cat in categories:
                        if cat not in stats["per_user"][email]["classifications"]:
                            stats["per_user"][email]["classifications"][cat] = 0
                        stats["per_user"][email]["classifications"][cat] += count
                        
                        if cat not in stats["totals"]["classifications"]:
                            stats["totals"]["classifications"][cat] = 0
                        stats["totals"]["classifications"][cat] += count
            
            return stats
    
    def get_all_users(self) -> List[str]:
        """Get all user emails."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT email FROM users")
            return [row["email"] for row in cursor.fetchall()]
