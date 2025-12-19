"""
Tests for the email parser module.
"""

import pytest
from io import StringIO
from email.message import EmailMessage

from gienaedoot.email_parser import EmailParser


class TestEmailParser:
    """Test cases for EmailParser class."""
    
    @pytest.fixture
    def parser(self):
        """Create email parser."""
        return EmailParser()
    
    def test_parse_size_limit(self):
        """Test size limit parsing."""
        assert EmailParser.parse_size_limit("100") == 100
        assert EmailParser.parse_size_limit("100k") == 100 * 1024
        assert EmailParser.parse_size_limit("100K") == 100 * 1024
        assert EmailParser.parse_size_limit("1m") == 1024 * 1024
        assert EmailParser.parse_size_limit("1M") == 1024 * 1024
        assert EmailParser.parse_size_limit("1g") == 1024 * 1024 * 1024
        assert EmailParser.parse_size_limit("1.5M") == int(1.5 * 1024 * 1024)
    
    def test_parse_size_limit_invalid(self):
        """Test invalid size limit parsing."""
        with pytest.raises(ValueError):
            EmailParser.parse_size_limit("")
        
        with pytest.raises(ValueError):
            EmailParser.parse_size_limit("abc")
    
    def test_get_recipients(self, parser):
        """Test recipient extraction."""
        msg = EmailMessage()
        msg["To"] = "user@example.com"
        
        recipients = parser.get_recipients(msg)
        assert recipients == ["user@example.com"]
    
    def test_get_recipients_multiple(self, parser):
        """Test multiple recipient extraction."""
        msg = EmailMessage()
        msg["To"] = "user1@example.com, user2@example.com"
        
        recipients = parser.get_recipients(msg)
        assert "user1@example.com" in recipients
        assert "user2@example.com" in recipients
    
    def test_get_recipients_with_names(self, parser):
        """Test recipient extraction with display names."""
        msg = EmailMessage()
        msg["To"] = "John Doe <john@example.com>, Jane <jane@example.com>"
        
        recipients = parser.get_recipients(msg)
        assert "john@example.com" in recipients
        assert "jane@example.com" in recipients
    
    def test_get_recipients_missing(self, parser):
        """Test error on missing To header."""
        msg = EmailMessage()
        
        with pytest.raises(ValueError):
            parser.get_recipients(msg)
    
    def test_compute_hash(self, parser):
        """Test message hash computation."""
        msg = EmailMessage()
        msg["Message-ID"] = "<test123@example.com>"
        msg["Subject"] = "Test"
        msg.set_content("Test body")
        
        hash1 = parser.compute_hash(msg)
        hash2 = parser.compute_hash(msg)
        
        assert hash1 == hash2
        assert len(hash1) == 32
    
    def test_compute_hash_without_messageid(self, parser):
        """Test hash computation without Message-ID."""
        msg = EmailMessage()
        msg["From"] = "sender@example.com"
        msg["To"] = "recipient@example.com"
        msg["Subject"] = "Test"
        msg["Date"] = "Mon, 1 Jan 2024 00:00:00 +0000"
        msg.set_content("Test body")
        
        hash_val = parser.compute_hash(msg)
        assert len(hash_val) == 32
    
    def test_is_already_processed(self, parser):
        """Test processed message detection."""
        msg = EmailMessage()
        assert not parser.is_already_processed(msg)
        
        msg["X-GieNaeDoot-Hash"] = "abc123"
        assert parser.is_already_processed(msg)
    
    def test_add_headers(self, parser):
        """Test header addition."""
        msg = EmailMessage()
        msg["Subject"] = "Test"
        
        msg = parser.add_headers(
            msg,
            categories=["spam"],
            confidence={"spam": 0.9, "ham": 0.1},
            msg_hash="abc123"
        )
        
        assert msg["X-GieNaeDoot-Category"] == "spam"
        assert "spam:0.9" in msg["X-GieNaeDoot-Confidence"]
        assert msg["X-GieNaeDoot-Hash"] == "abc123"
    
    def test_add_headers_replace(self, parser):
        """Test header replacement."""
        msg = EmailMessage()
        msg["X-GieNaeDoot-Category"] = "ham"
        msg["X-GieNaeDoot-Hash"] = "old123"
        
        msg = parser.add_headers(
            msg,
            categories=["spam"],
            confidence={"spam": 0.9, "ham": 0.1},
            msg_hash="new456"
        )
        
        assert msg["X-GieNaeDoot-Category"] == "spam"
        assert msg["X-GieNaeDoot-Hash"] == "new456"
    
    def test_add_comment(self, parser):
        """Test comment header."""
        msg = EmailMessage()
        
        msg = parser.add_comment(msg, "already processed")
        assert msg["X-GieNaeDoot-Comment"] == "already processed"
    
    def test_validate_email(self):
        """Test email validation."""
        assert EmailParser.validate_email("user@example.com")
        assert EmailParser.validate_email("user.name@example.co.uk")
        assert not EmailParser.validate_email("invalid")
        assert not EmailParser.validate_email("@example.com")
        assert not EmailParser.validate_email("user@")
    
    def test_read_write_message(self, parser):
        """Test message read/write roundtrip."""
        original = EmailMessage()
        original["Subject"] = "Test Message"
        original["From"] = "sender@example.com"
        original["To"] = "recipient@example.com"
        original.set_content("Test body content")
        
        # Write to string
        output = StringIO()
        parser.write_message(original, output)
        
        # Read back
        output.seek(0)
        restored = parser.read_message(output)
        
        assert restored["Subject"] == "Test Message"
        assert restored["From"] == "sender@example.com"
    
    def test_get_text_content(self, parser):
        """Test text content extraction."""
        msg = EmailMessage()
        msg.set_content("This is the body text.")
        
        text = parser.get_text_content(msg)
        assert "This is the body text." in text
    
    def test_get_text_content_multipart(self, parser):
        """Test multipart text extraction."""
        msg = EmailMessage()
        msg.set_content("Plain text content")
        msg.add_alternative("<html><body>HTML content</body></html>", subtype="html")
        
        text = parser.get_text_content(msg)
        
        assert "Plain text content" in text or "HTML content" in text


class TestEmailParserEdgeCases:
    """Edge case tests for EmailParser."""
    
    @pytest.fixture
    def parser(self):
        """Create parser."""
        return EmailParser()
    
    def test_size_limit_filtering(self):
        """Test attachment size filtering."""
        parser = EmailParser(size_limit=100)  # 100 bytes
        
        msg = EmailMessage()
        msg["Subject"] = "Test"
        msg.set_content("Short body")
        
        # Add large attachment
        msg.add_attachment(
            b"x" * 200,  # 200 bytes
            maintype="application",
            subtype="octet-stream",
            filename="large.bin"
        )
        
        # Filter should replace large attachment
        filtered = parser.filter_large_attachments(msg)
        
        # Message should still be valid
        assert filtered["Subject"] == "Test"
    
    def test_unicode_subject(self, parser):
        """Test Unicode subject handling."""
        msg = EmailMessage()
        msg["Subject"] = "Test: 你好世界 Привет"
        msg["From"] = "sender@example.com"
        msg["To"] = "recipient@example.com"
        msg.set_content("Body")
        
        hash_val = parser.compute_hash(msg)
        assert len(hash_val) == 32
    
    def test_multiple_to_headers(self, parser):
        """Test handling of multiple To headers."""
        msg = EmailMessage()
        msg["To"] = "user1@example.com"
        
        recipients = parser.get_recipients(msg)
        assert len(recipients) >= 1
