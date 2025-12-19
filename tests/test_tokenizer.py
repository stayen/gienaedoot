"""
Tests for the tokenizer module.
"""

import pytest
from email.message import EmailMessage

from gienaedoot.tokenizer import Tokenizer


class TestTokenizer:
    """Test cases for Tokenizer class."""
    
    def test_basic_tokenization(self):
        """Test basic word tokenization."""
        tokenizer = Tokenizer(use_stop_words=False)
        tokens = tokenizer.tokenize("Hello world this is a test")
        
        assert "hello" in tokens
        assert "world" in tokens
        assert "test" in tokens
    
    def test_stop_word_filtering(self):
        """Test that stop words are filtered."""
        tokenizer = Tokenizer(use_stop_words=True)
        tokens = tokenizer.tokenize("The quick brown fox jumps over the lazy dog")
        
        assert "the" not in tokens
        assert "over" not in tokens
        assert "quick" in tokens
        assert "brown" in tokens
        assert "fox" in tokens
    
    def test_url_tokenization(self):
        """Test URL extraction and tokenization."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("Visit https://example.com/path/to/page")
        
        assert any("url*example.com" in t for t in tokens)
        assert any("tld*com" in t for t in tokens)
    
    def test_email_tokenization(self):
        """Test email address extraction."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("Contact us at info@example.com")
        
        assert any("email*info@example.com" in t for t in tokens)
        assert any("emaildomain*example.com" in t for t in tokens)
    
    def test_html_stripping(self):
        """Test HTML tag removal."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("<p>Hello <b>world</b></p>")
        
        assert "hello" in tokens
        assert "world" in tokens
        assert "<p>" not in tokens
        assert "<b>" not in tokens
    
    def test_prefix_application(self):
        """Test token prefix."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("test message", prefix="subject*")
        
        assert "subject*test" in tokens
        assert "subject*message" in tokens
    
    def test_min_max_length(self):
        """Test token length filtering."""
        tokenizer = Tokenizer(min_length=3, max_length=10)
        tokens = tokenizer.tokenize("a ab abc abcdefghijk")
        
        assert "a" not in tokens
        assert "ab" not in tokens
        assert "abc" in tokens
        assert "abcdefghijk" not in tokens
    
    def test_number_filtering(self):
        """Test that pure numbers are filtered."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("Order 12345 received")
        
        assert "12345" not in tokens
        assert "order" in tokens
        assert "received" in tokens
    
    def test_tokenize_message(self):
        """Test email message tokenization."""
        msg = EmailMessage()
        msg["Subject"] = "Test Subject"
        msg["From"] = "sender@example.com"
        msg["To"] = "recipient@example.com"
        msg.set_content("This is the body text.")
        
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize_message(msg)
        
        assert any("subject*" in t for t in tokens)
        assert any("from*" in t for t in tokens)
        assert any("body*" in t for t in tokens)
    
    def test_empty_input(self):
        """Test handling of empty input."""
        tokenizer = Tokenizer()
        
        assert tokenizer.tokenize("") == []
        assert tokenizer.tokenize(None) == []


class TestTokenizerEdgeCases:
    """Edge case tests for Tokenizer."""
    
    def test_unicode_text(self):
        """Test Unicode text handling."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("Привет мир 你好世界")
        
        # Should handle gracefully
        assert isinstance(tokens, list)
    
    def test_special_characters(self):
        """Test special character handling."""
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize("hello@#$%^&*world")
        
        assert "hello" in tokens
        assert "world" in tokens
    
    def test_multipart_message(self):
        """Test multipart email message."""
        msg = EmailMessage()
        msg["Subject"] = "Multipart Test"
        msg["From"] = "sender@example.com"
        msg["To"] = "recipient@example.com"
        msg.set_content("Plain text part")
        msg.add_alternative("<html><body>HTML part</body></html>", subtype="html")
        
        tokenizer = Tokenizer()
        tokens = tokenizer.tokenize_message(msg)
        
        assert len(tokens) > 0
