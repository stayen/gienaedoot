"""
Tests for the database module.
"""

import pytest
import tempfile
import os
from datetime import datetime, timedelta

from gienaedoot.database import Database


class TestDatabase:
    """Test cases for Database class."""
    
    @pytest.fixture
    def db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        db = Database(db_path)
        yield db
        
        # Cleanup
        os.unlink(db_path)
    
    def test_user_creation(self, db):
        """Test user creation and retrieval."""
        user_id = db.get_or_create_user("test@example.com")
        assert user_id > 0
        
        # Same user should return same ID
        user_id2 = db.get_or_create_user("test@example.com")
        assert user_id == user_id2
        
        # Case insensitive
        user_id3 = db.get_or_create_user("TEST@EXAMPLE.COM")
        assert user_id == user_id3
    
    def test_category_creation(self, db):
        """Test category creation."""
        cat_id = db.get_or_create_category("custom")
        assert cat_id > 0
        
        # Default categories should exist
        spam_id = db.get_or_create_category("spam")
        ham_id = db.get_or_create_category("ham")
        
        assert spam_id > 0
        assert ham_id > 0
        assert spam_id != ham_id
    
    def test_category_exclusivity(self, db):
        """Test category exclusivity check."""
        assert db.is_category_exclusive("spam")
        assert db.is_category_exclusive("ham")
        
        db.get_or_create_category("custom", is_exclusive=False)
        assert not db.is_category_exclusive("custom")
    
    def test_token_stats(self, db):
        """Test token statistics updates."""
        user_id = db.get_or_create_user("test@example.com")
        cat_id = db.get_or_create_category("spam")
        
        tokens = ["test", "token", "spam"]
        db.update_token_stats(user_id, cat_id, tokens, increment=1)
        
        stats = db.get_token_stats(user_id, tokens)
        
        assert "test" in stats
        assert stats["test"]["spam"] == 1
    
    def test_message_counts(self, db):
        """Test message count updates."""
        user_id = db.get_or_create_user("test@example.com")
        spam_id = db.get_or_create_category("spam")
        ham_id = db.get_or_create_category("ham")
        
        db.update_message_count(user_id, spam_id, increment=5)
        db.update_message_count(user_id, ham_id, increment=10)
        
        counts = db.get_message_counts(user_id)
        
        assert counts["spam"] == 5
        assert counts["ham"] == 10
    
    def test_message_storage(self, db):
        """Test message hash storage."""
        user_id = db.get_or_create_user("test@example.com")
        msg_hash = "abc123def456"
        categories = ["spam"]
        
        db.store_message(msg_hash, user_id, categories, is_trained=False)
        
        result = db.get_message_by_hash(msg_hash)
        assert result is not None
        assert result["hash"] == msg_hash
    
    def test_message_not_found(self, db):
        """Test message lookup for non-existent hash."""
        result = db.get_message_by_hash("nonexistent")
        assert result is None
    
    def test_classification_logging(self, db):
        """Test classification log entries."""
        user_id = db.get_or_create_user("test@example.com")
        
        db.log_classification(
            user_id=user_id,
            msg_hash="test123",
            categories=["spam"],
            confidence={"spam": 0.9, "ham": 0.1},
            is_training=False
        )
        
        # Should not raise
        stats = db.get_statistics()
        assert "per_user" in stats
    
    def test_statistics_export(self, db):
        """Test statistics retrieval."""
        user_id = db.get_or_create_user("test@example.com")
        
        # Log some classifications
        for i in range(5):
            db.log_classification(
                user_id=user_id,
                msg_hash=f"msg{i}",
                categories=["spam"],
                confidence={"spam": 0.9, "ham": 0.1},
                is_training=False
            )
        
        stats = db.get_statistics()
        
        assert "date_range" in stats
        assert "per_user" in stats
        assert "totals" in stats
    
    def test_expire_messages(self, db):
        """Test message expiration."""
        user_id = db.get_or_create_user("test@example.com")
        
        # Store some messages
        for i in range(3):
            db.store_message(f"hash{i}", user_id, ["spam"], is_trained=True)
        
        # Expire with 0 days should remove all
        count = db.expire_old_messages(days=0)
        assert count == 3
    
    def test_get_all_users(self, db):
        """Test getting all users."""
        db.get_or_create_user("user1@example.com")
        db.get_or_create_user("user2@example.com")
        
        users = db.get_all_users()
        
        assert "user1@example.com" in users
        assert "user2@example.com" in users
    
    def test_get_all_categories(self, db):
        """Test getting all categories."""
        categories = db.get_all_categories()
        
        # Default categories should exist
        names = [c["name"] for c in categories]
        assert "spam" in names
        assert "ham" in names


class TestDatabaseEdgeCases:
    """Edge case tests for Database."""
    
    @pytest.fixture
    def db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        db = Database(db_path)
        yield db
        
        os.unlink(db_path)
    
    def test_negative_increment(self, db):
        """Test negative token increments (untraining)."""
        user_id = db.get_or_create_user("test@example.com")
        cat_id = db.get_or_create_category("spam")
        
        tokens = ["test"]
        db.update_token_stats(user_id, cat_id, tokens, increment=5)
        db.update_token_stats(user_id, cat_id, tokens, increment=-3)
        
        stats = db.get_token_stats(user_id, tokens)
        assert stats["test"]["spam"] == 2
    
    def test_token_cleanup_on_zero(self, db):
        """Test that zero-count tokens are cleaned up."""
        user_id = db.get_or_create_user("test@example.com")
        cat_id = db.get_or_create_category("spam")
        
        tokens = ["test"]
        db.update_token_stats(user_id, cat_id, tokens, increment=1)
        db.update_token_stats(user_id, cat_id, tokens, increment=-1)
        
        stats = db.get_token_stats(user_id, tokens)
        assert "test" not in stats or "spam" not in stats.get("test", {})
