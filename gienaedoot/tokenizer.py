"""
Tokenizer module for extracting features from email content.

Implements tokenization strategies similar to those used in DSPAM
and other Bayesian spam filters.
"""

import re
import html
from typing import Set, List, Optional
from email.message import Message
from urllib.parse import urlparse


class Tokenizer:
    """
    Tokenizer for email messages.
    
    Extracts tokens (features) from email headers and body text,
    applying various normalization and filtering strategies.
    """
    
    # Common stop words that provide little discriminative value
    STOP_WORDS: Set[str] = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
        "be", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "must", "shall", "can", "need",
        "it", "its", "this", "that", "these", "those", "i", "you", "he",
        "she", "we", "they", "me", "him", "her", "us", "them", "my", "your",
        "his", "our", "their", "what", "which", "who", "whom", "when",
        "where", "why", "how", "all", "each", "every", "both", "few",
        "more", "most", "other", "some", "such", "no", "not", "only",
        "same", "so", "than", "too", "very", "just", "also", "now",
    }
    
    # Minimum token length
    MIN_TOKEN_LENGTH: int = 2
    
    # Maximum token length
    MAX_TOKEN_LENGTH: int = 50
    
    def __init__(
        self,
        use_stop_words: bool = True,
        min_length: int = 2,
        max_length: int = 50,
        include_headers: bool = True,
    ):
        """
        Initialize tokenizer with configuration.
        
        Args:
            use_stop_words: Whether to filter out stop words
            min_length: Minimum token length
            max_length: Maximum token length
            include_headers: Whether to tokenize email headers
        """
        self.use_stop_words = use_stop_words
        self.min_length = min_length
        self.max_length = max_length
        self.include_headers = include_headers
        
        # Regex patterns
        self._word_pattern = re.compile(r"[a-zA-Z0-9][\w'-]*[a-zA-Z0-9]|[a-zA-Z0-9]")
        self._url_pattern = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+")
        self._email_pattern = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
        self._html_tag_pattern = re.compile(r"<[^>]+>")
        self._number_pattern = re.compile(r"^\d+$")
    
    def tokenize(self, text: str, prefix: str = "") -> List[str]:
        """
        Tokenize text content.
        
        Args:
            text: Text to tokenize
            prefix: Optional prefix for tokens (e.g., "subject*", "from*")
        
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        tokens: List[str] = []
        
        # Strip HTML tags if present
        text = self._strip_html(text)
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Extract and tokenize URLs separately
        url_tokens = self._tokenize_urls(text, prefix)
        tokens.extend(url_tokens)
        
        # Remove URLs from text for regular tokenization
        text = self._url_pattern.sub(" ", text)
        
        # Extract and tokenize email addresses
        email_tokens = self._tokenize_emails(text, prefix)
        tokens.extend(email_tokens)
        
        # Remove email addresses
        text = self._email_pattern.sub(" ", text)
        
        # Find all words
        words = self._word_pattern.findall(text.lower())
        
        for word in words:
            # Skip if too short or too long
            if len(word) < self.min_length or len(word) > self.max_length:
                continue
            
            # Skip pure numbers
            if self._number_pattern.match(word):
                continue
            
            # Skip stop words if configured
            if self.use_stop_words and word in self.STOP_WORDS:
                continue
            
            token = f"{prefix}{word}" if prefix else word
            tokens.append(token)
        
        return tokens
    
    def tokenize_message(self, msg: Message) -> List[str]:
        """
        Tokenize an email message.
        
        Args:
            msg: Email message object
        
        Returns:
            List of all tokens from the message
        """
        tokens: List[str] = []
        
        # Tokenize headers
        if self.include_headers:
            tokens.extend(self._tokenize_headers(msg))
        
        # Tokenize body
        tokens.extend(self._tokenize_body(msg))
        
        return tokens
    
    def _tokenize_headers(self, msg: Message) -> List[str]:
        """Tokenize email headers."""
        tokens: List[str] = []
        
        # Subject
        subject = msg.get("Subject", "")
        if subject:
            tokens.extend(self.tokenize(str(subject), "subject*"))
        
        # From
        from_addr = msg.get("From", "")
        if from_addr:
            tokens.extend(self.tokenize(str(from_addr), "from*"))
        
        # Reply-To
        reply_to = msg.get("Reply-To", "")
        if reply_to:
            tokens.extend(self.tokenize(str(reply_to), "replyto*"))
        
        # Content-Type
        content_type = msg.get("Content-Type", "")
        if content_type:
            tokens.append(f"ctype*{content_type.split(';')[0].strip().lower()}")
        
        # X-Mailer
        mailer = msg.get("X-Mailer", "")
        if mailer:
            tokens.extend(self.tokenize(str(mailer), "mailer*"))
        
        # Check for suspicious header patterns
        if msg.get("X-Priority") == "1":
            tokens.append("header*high-priority")
        
        if "bulk" in msg.get("Precedence", "").lower():
            tokens.append("header*bulk-precedence")
        
        return tokens
    
    def _tokenize_body(self, msg: Message) -> List[str]:
        """Tokenize email body."""
        tokens: List[str] = []
        
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                
                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        text = self._decode_payload(payload, part)
                        tokens.extend(self.tokenize(text, "body*"))
                
                elif content_type == "text/html":
                    payload = part.get_payload(decode=True)
                    if payload:
                        text = self._decode_payload(payload, part)
                        tokens.extend(self.tokenize(text, "html*"))
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                text = self._decode_payload(payload, msg)
                content_type = msg.get_content_type()
                prefix = "html*" if content_type == "text/html" else "body*"
                tokens.extend(self.tokenize(text, prefix))
        
        return tokens
    
    def _decode_payload(self, payload: bytes, part: Message) -> str:
        """Decode payload bytes to string."""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except (UnicodeDecodeError, LookupError):
            try:
                return payload.decode("utf-8", errors="replace")
            except UnicodeDecodeError:
                return payload.decode("latin-1", errors="replace")
    
    def _strip_html(self, text: str) -> str:
        """Remove HTML tags from text."""
        return self._html_tag_pattern.sub(" ", text)
    
    def _tokenize_urls(self, text: str, prefix: str) -> List[str]:
        """Extract and tokenize URLs."""
        tokens: List[str] = []
        
        for url_match in self._url_pattern.finditer(text):
            url = url_match.group()
            try:
                parsed = urlparse(url)
                
                # Add domain token
                if parsed.netloc:
                    domain = parsed.netloc.lower()
                    tokens.append(f"{prefix}url*{domain}")
                    
                    # Add top-level domain
                    parts = domain.split(".")
                    if len(parts) >= 2:
                        tld = parts[-1]
                        tokens.append(f"{prefix}tld*{tld}")
                
                # Add path components
                if parsed.path and parsed.path != "/":
                    path_parts = parsed.path.strip("/").split("/")
                    for part in path_parts[:3]:  # Limit path depth
                        if part and len(part) <= 30:
                            tokens.append(f"{prefix}urlpath*{part.lower()}")
                
            except Exception:
                pass
        
        return tokens
    
    def _tokenize_emails(self, text: str, prefix: str) -> List[str]:
        """Extract and tokenize email addresses."""
        tokens: List[str] = []
        
        for email_match in self._email_pattern.finditer(text):
            email = email_match.group().lower()
            tokens.append(f"{prefix}email*{email}")
            
            # Add domain
            if "@" in email:
                domain = email.split("@")[1]
                tokens.append(f"{prefix}emaildomain*{domain}")
        
        return tokens
