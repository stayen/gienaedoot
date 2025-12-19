"""
Tests for the classifier module.
"""

import pytest
import tempfile
import os

from gienaedoot.classifier import BayesianClassifier
from gienaedoot.database import Database
from gienaedoot.tokenizer import Tokenizer


class TestBayesianClassifier:
    """Test cases for BayesianClassifier."""
    
    @pytest.fixture
    def classifier(self):
        """Create classifier with temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        db = Database(db_path)
        tokenizer = Tokenizer()
        classifier = BayesianClassifier(db, tokenizer)
        
        yield classifier
        
        os.unlink(db_path)
    
    def test_untrained_classification(self, classifier):
        """Test classification with no training data."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        categories, confidence = classifier.classify(
            ["hello", "world"],
            user_id
        )
        
        # Should default to ham with neutral confidence
        assert "ham" in categories
        assert confidence["ham"] == 0.5
        assert confidence["spam"] == 0.5
    
    def test_spam_training(self, classifier):
        """Test training with spam messages."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train with spam tokens
        spam_tokens = [
            "free", "money", "winner", "click", "urgent",
            "buy", "discount", "offer", "limited", "act"
        ]
        
        for i in range(10):
            classifier.train(
                tokens=spam_tokens,
                user_id=user_id,
                categories=["spam"],
                msg_hash=f"spam_msg_{i}"
            )
        
        # Train with ham tokens
        ham_tokens = [
            "meeting", "report", "schedule", "project",
            "deadline", "review", "update", "team", "work", "office"
        ]
        
        for i in range(10):
            classifier.train(
                tokens=ham_tokens,
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"ham_msg_{i}"
            )
        
        # Classify spam-like message
        categories, confidence = classifier.classify(
            ["free", "money", "winner", "click"],
            user_id
        )
        
        assert confidence["spam"] > 0.5
    
    def test_ham_classification(self, classifier):
        """Test ham classification after training."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train with spam tokens
        spam_tokens = ["spam", "junk", "advertisement"]
        for i in range(10):
            classifier.train(
                tokens=spam_tokens,
                user_id=user_id,
                categories=["spam"],
                msg_hash=f"spam_{i}"
            )
        
        # Train with ham tokens
        ham_tokens = ["work", "meeting", "schedule"]
        for i in range(10):
            classifier.train(
                tokens=ham_tokens,
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"ham_{i}"
            )
        
        # Classify ham-like message
        categories, confidence = classifier.classify(
            ["work", "meeting", "schedule"],
            user_id
        )
        
        assert "ham" in categories
        assert confidence["ham"] > 0.5
    
    def test_category_conflict_error(self, classifier):
        """Test that spam+ham categories raise error."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        with pytest.raises(ValueError, match="mutually exclusive"):
            classifier.train(
                tokens=["test"],
                user_id=user_id,
                categories=["spam", "ham"],
                msg_hash="test_msg"
            )
    
    def test_auxiliary_categories(self, classifier):
        """Test auxiliary category classification."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train with newsletter tokens
        newsletter_tokens = ["newsletter", "subscribe", "weekly", "digest"]
        for i in range(10):
            classifier.train(
                tokens=newsletter_tokens,
                user_id=user_id,
                categories=["ham", "newsletter"],
                msg_hash=f"newsletter_{i}"
            )
        
        # Train with regular ham
        ham_tokens = ["work", "report", "meeting"]
        for i in range(10):
            classifier.train(
                tokens=ham_tokens,
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"ham_{i}"
            )
        
        # Classify newsletter
        categories, confidence = classifier.classify(
            ["newsletter", "weekly", "digest"],
            user_id
        )
        
        # Should be ham and possibly newsletter
        assert "ham" in categories
    
    def test_empty_tokens(self, classifier):
        """Test classification with empty tokens."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        categories, confidence = classifier.classify([], user_id)
        
        assert "ham" in categories
    
    def test_untrain_previous(self, classifier):
        """Test untraining previous classification."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        tokens = ["test", "message"]
        msg_hash = "test_hash"
        
        # Initial training as spam
        classifier.train(
            tokens=tokens,
            user_id=user_id,
            categories=["spam"],
            msg_hash=msg_hash
        )
        
        # Retrain as ham (should untrain spam first)
        classifier.train(
            tokens=tokens,
            user_id=user_id,
            categories=["ham"],
            msg_hash=msg_hash,
            untrain_previous=True
        )
        
        # Verify message is now ham
        msg = classifier.db.get_message_by_hash(msg_hash)
        assert "ham" in msg["categories"]
    
    def test_token_analysis(self, classifier):
        """Test token analysis output."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train some data
        classifier.train(
            tokens=["spam", "bad", "junk"],
            user_id=user_id,
            categories=["spam"],
            msg_hash="spam1"
        )
        
        analysis = classifier.get_token_analysis(
            ["spam", "bad", "unknown"],
            user_id,
            top_n=5
        )
        
        assert "spam" in analysis
        assert len(analysis["spam"]) > 0


class TestClassifierEdgeCases:
    """Edge case tests for classifier."""
    
    @pytest.fixture
    def classifier(self):
        """Create classifier with temporary database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        db = Database(db_path)
        classifier = BayesianClassifier(db)
        
        yield classifier
        
        os.unlink(db_path)
    
    def test_single_token(self, classifier):
        """Test classification with single token."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train
        for i in range(10):
            classifier.train(
                tokens=["spam"],
                user_id=user_id,
                categories=["spam"],
                msg_hash=f"s{i}"
            )
            classifier.train(
                tokens=["ham"],
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"h{i}"
            )
        
        categories, confidence = classifier.classify(["spam"], user_id)
        assert confidence["spam"] > 0.5
    
    def test_many_tokens(self, classifier):
        """Test classification with many tokens."""
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train
        spam_tokens = [f"spamword{i}" for i in range(100)]
        ham_tokens = [f"hamword{i}" for i in range(100)]
        
        for i in range(10):
            classifier.train(
                tokens=spam_tokens,
                user_id=user_id,
                categories=["spam"],
                msg_hash=f"spam_{i}"
            )
            classifier.train(
                tokens=ham_tokens,
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"ham_{i}"
            )
        
        # Classify with subset
        categories, confidence = classifier.classify(
            spam_tokens[:50],
            user_id
        )
        
        assert "spam" in categories or "ham" in categories
    
    def test_threshold_adjustment(self, classifier):
        """Test classification threshold."""
        classifier.threshold = 0.9  # Very high threshold
        
        user_id = classifier.db.get_or_create_user("test@example.com")
        
        # Train minimal data
        classifier.train(
            tokens=["spam"],
            user_id=user_id,
            categories=["spam"],
            msg_hash="s1"
        )
        classifier.train(
            tokens=["ham"],
            user_id=user_id,
            categories=["ham"],
            msg_hash="h1"
        )
        
        # Repeat to get enough training messages
        for i in range(10):
            classifier.train(
                tokens=["spam"],
                user_id=user_id,
                categories=["spam"],
                msg_hash=f"spam_{i}"
            )
            classifier.train(
                tokens=["ham"],
                user_id=user_id,
                categories=["ham"],
                msg_hash=f"ham_{i}"
            )
        
        # With high threshold, should default to ham
        categories, _ = classifier.classify(["neutral"], user_id)
        assert "ham" in categories
