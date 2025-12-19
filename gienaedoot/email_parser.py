"""
Email parser module for handling email messages.

Provides functionality for:
- Parsing email messages from stdin
- Extracting recipients
- Adding/modifying X-GieNaeDoot headers
- Handling MIME attachments with size limits
- Generating message hashes
"""

import email
import hashlib
import re
from email.message import Message
from email.policy import EmailPolicy, default
from email.utils import parseaddr, getaddresses
from typing import List, Optional, Tuple
import sys


class EmailParser:
    """
    Email message parser and manipulator.
    
    Handles reading, parsing, and modifying email messages
    with support for gienaedoot-specific headers.
    """
    
    # Custom header prefix
    HEADER_PREFIX = "X-GieNaeDoot"
    
    # Header names
    HEADER_CATEGORY = f"{HEADER_PREFIX}-Category"
    HEADER_CONFIDENCE = f"{HEADER_PREFIX}-Confidence"
    HEADER_HASH = f"{HEADER_PREFIX}-Hash"
    HEADER_COMMENT = f"{HEADER_PREFIX}-Comment"
    
    # Default attachment size limit (20MB)
    DEFAULT_SIZE_LIMIT = 20 * 1024 * 1024
    
    def __init__(self, size_limit: Optional[int] = None):
        """
        Initialize parser.
        
        Args:
            size_limit: Maximum attachment size in bytes (None for default)
        """
        self.size_limit = size_limit or self.DEFAULT_SIZE_LIMIT
    
    @staticmethod
    def parse_size_limit(size_str: str) -> int:
        """
        Parse size limit string like "200k", "13M".
        
        Args:
            size_str: Size string with optional suffix (k, K, m, M, g, G)
        
        Returns:
            Size in bytes
        
        Raises:
            ValueError: If format is invalid
        """
        size_str = size_str.strip()
        
        if not size_str:
            raise ValueError("Empty size string")
        
        # Check for suffix
        suffix = size_str[-1].upper()
        multipliers = {
            "K": 1024,
            "M": 1024 * 1024,
            "G": 1024 * 1024 * 1024,
        }
        
        if suffix in multipliers:
            number = size_str[:-1]
            multiplier = multipliers[suffix]
        else:
            number = size_str
            multiplier = 1
        
        try:
            value = float(number)
            return int(value * multiplier)
        except ValueError:
            raise ValueError(f"Invalid size format: {size_str}")
    
    def read_message(self, input_stream=None) -> Message:
        """
        Read email message from input stream.
        
        Args:
            input_stream: Input stream (defaults to stdin)
        
        Returns:
            Parsed email message
        """
        if input_stream is None:
            input_stream = sys.stdin
        
        if hasattr(input_stream, 'buffer'):
            # Text mode stdin - read as text
            raw_input = input_stream.read()
            msg = email.message_from_string(raw_input, policy=default)
        else:
            # Binary mode - read as bytes
            raw_input = input_stream.read()
            msg = email.message_from_bytes(raw_input, policy=default)
        
        return msg
    
    def write_message(self, msg: Message, output_stream=None) -> None:
        """
        Write email message to output stream.
        
        Args:
            msg: Email message
            output_stream: Output stream (defaults to stdout)
        """
        if output_stream is None:
            output_stream = sys.stdout
        
        output_stream.write(msg.as_string())
    
    def get_recipients(self, msg: Message) -> List[str]:
        """
        Extract recipients from email message.
        
        Args:
            msg: Email message
        
        Returns:
            List of recipient email addresses (lowercase)
        
        Raises:
            ValueError: If no valid recipients found
        """
        recipients: List[str] = []
        
        # Get To header
        to_header = msg.get("To", "")
        if to_header:
            addresses = getaddresses([str(to_header)])
            for name, addr in addresses:
                if addr and "@" in addr:
                    recipients.append(addr.lower())
        
        if not recipients:
            raise ValueError("No valid recipients found in 'To' header")
        
        return recipients
    
    def compute_hash(self, msg: Message) -> str:
        """
        Compute unique hash for message.
        
        Uses Message-ID if available, otherwise computes
        hash from key headers and content.
        
        Args:
            msg: Email message
        
        Returns:
            Hex digest of message hash
        """
        hasher = hashlib.sha256()
        
        # Use Message-ID if available
        message_id = msg.get("Message-ID")
        if message_id:
            hasher.update(str(message_id).encode())
            return hasher.hexdigest()[:32]
        
        # Otherwise, compute from headers and body
        headers_to_hash = ["From", "To", "Subject", "Date"]
        for header in headers_to_hash:
            value = msg.get(header, "")
            hasher.update(str(value).encode())
        
        # Add body content
        if msg.is_multipart():
            for part in msg.walk():
                payload = part.get_payload(decode=True)
                if payload:
                    hasher.update(payload)
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                hasher.update(payload)
        
        return hasher.hexdigest()[:32]
    
    def get_existing_hash(self, msg: Message) -> Optional[str]:
        """
        Get existing X-GieNaeDoot-Hash from message.
        
        Args:
            msg: Email message
        
        Returns:
            Hash value or None if not present
        """
        return msg.get(self.HEADER_HASH)
    
    def is_already_processed(self, msg: Message) -> bool:
        """
        Check if message was already processed by gienaedoot.
        
        Args:
            msg: Email message
        
        Returns:
            True if message has gienaedoot headers
        """
        return msg.get(self.HEADER_HASH) is not None
    
    def add_headers(
        self,
        msg: Message,
        categories: List[str],
        confidence: dict,
        msg_hash: str
    ) -> Message:
        """
        Add or replace gienaedoot headers.
        
        Args:
            msg: Email message
            categories: List of assigned categories
            confidence: Dict of category -> probability
            msg_hash: Message hash
        
        Returns:
            Modified message
        """
        # Remove existing gienaedoot headers
        self._remove_headers(msg)
        
        # Add new headers
        # Category header (comma-separated)
        msg[self.HEADER_CATEGORY] = ", ".join(categories)
        
        # Confidence header (comma-separated category:probability pairs)
        confidence_parts = [
            f"{cat}:{prob:.6f}" 
            for cat, prob in sorted(confidence.items())
        ]
        msg[self.HEADER_CONFIDENCE] = ", ".join(confidence_parts)
        
        # Hash header
        msg[self.HEADER_HASH] = msg_hash
        
        return msg
    
    def add_comment(self, msg: Message, comment: str) -> Message:
        """
        Add comment header.
        
        Args:
            msg: Email message
            comment: Comment text
        
        Returns:
            Modified message
        """
        # Remove existing comment if any
        if self.HEADER_COMMENT in msg:
            del msg[self.HEADER_COMMENT]
        
        msg[self.HEADER_COMMENT] = comment
        return msg
    
    def _remove_headers(self, msg: Message) -> None:
        """Remove all gienaedoot headers."""
        headers_to_remove = [
            self.HEADER_CATEGORY,
            self.HEADER_CONFIDENCE,
            self.HEADER_HASH,
            self.HEADER_COMMENT,
        ]
        
        for header in headers_to_remove:
            while header in msg:
                del msg[header]
    
    def filter_large_attachments(self, msg: Message) -> Message:
        """
        Filter out attachments larger than size limit.
        
        Replaces large attachments with placeholder text.
        
        Args:
            msg: Email message
        
        Returns:
            Modified message
        """
        if not msg.is_multipart():
            return msg
        
        for part in msg.walk():
            if part.is_multipart():
                continue
            
            # Check content disposition
            content_disposition = part.get("Content-Disposition", "")
            if "attachment" in content_disposition.lower():
                payload = part.get_payload(decode=True)
                if payload and len(payload) > self.size_limit:
                    # Replace with placeholder
                    part.set_payload(
                        f"[Attachment removed: exceeded size limit of "
                        f"{self.size_limit} bytes]"
                    )
                    part.set_type("text/plain")
        
        return msg
    
    def get_text_content(
        self,
        msg: Message,
        skip_large: bool = True
    ) -> str:
        """
        Extract text content from message.
        
        Args:
            msg: Email message
            skip_large: Whether to skip large attachments
        
        Returns:
            Concatenated text content
        """
        text_parts: List[str] = []
        
        if msg.is_multipart():
            for part in msg.walk():
                if part.is_multipart():
                    continue
                
                content_type = part.get_content_type()
                
                # Skip non-text parts
                if not content_type.startswith("text/"):
                    continue
                
                # Check size
                if skip_large:
                    payload = part.get_payload(decode=True)
                    if payload and len(payload) > self.size_limit:
                        continue
                
                try:
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or "utf-8"
                        text = payload.decode(charset, errors="replace")
                        text_parts.append(text)
                except Exception:
                    pass
        else:
            try:
                payload = msg.get_payload(decode=True)
                if payload:
                    charset = msg.get_content_charset() or "utf-8"
                    text = payload.decode(charset, errors="replace")
                    text_parts.append(text)
            except Exception:
                pass
        
        return "\n".join(text_parts)
    
    @staticmethod
    def validate_email(email_addr: str) -> bool:
        """
        Validate email address format.
        
        Args:
            email_addr: Email address to validate
        
        Returns:
            True if valid format
        """
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email_addr))
