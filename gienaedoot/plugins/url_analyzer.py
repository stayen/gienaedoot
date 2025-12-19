"""
Example plugin: URL Analyzer

This plugin analyzes URLs in email messages to detect
potentially suspicious domains commonly used in spam.
"""

from typing import Dict, List, Tuple
from email.message import Message
import re

# Import from parent package
from ..plugin_base import ClassifierPlugin


class URLAnalyzerPlugin(ClassifierPlugin):
    """
    Analyzes URLs in email messages for spam indicators.
    
    Checks for:
    - Known spam domains
    - URL shorteners
    - Suspicious TLDs
    - Obfuscated URLs
    """
    
    name = "url_analyzer"
    version = "1.0.0"
    description = "Analyzes URLs for spam indicators"
    priority = 150
    
    # Known suspicious TLDs (frequently used in spam)
    SUSPICIOUS_TLDS = {
        ".xyz", ".top", ".work", ".click", ".link", ".info",
        ".biz", ".ru", ".cn", ".tk", ".ml", ".ga", ".cf"
    }
    
    # URL shortener domains
    URL_SHORTENERS = {
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
        "is.gd", "buff.ly", "adf.ly", "j.mp", "rb.gy"
    }
    
    # Regex for finding URLs
    URL_PATTERN = re.compile(
        r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'
    )
    
    def classify(
        self,
        msg: Message,
        tokens: List[str],
        existing_categories: List[str],
        existing_confidence: Dict[str, float]
    ) -> Tuple[List[str], Dict[str, float]]:
        """Analyze URLs and adjust spam probability."""
        
        # Extract message text
        text = self._get_text_content(msg)
        
        # Find all URLs
        urls = self.URL_PATTERN.findall(text)
        
        spam_boost = 0.0
        
        for url in urls:
            url_lower = url.lower()
            
            # Check for suspicious TLDs
            for tld in self.SUSPICIOUS_TLDS:
                if tld in url_lower:
                    spam_boost += 0.05
                    break
            
            # Check for URL shorteners
            for shortener in self.URL_SHORTENERS:
                if shortener in url_lower:
                    spam_boost += 0.08
                    break
            
            # Check for IP addresses in URLs
            if re.search(r'https?://\d+\.\d+\.\d+\.\d+', url_lower):
                spam_boost += 0.1
            
            # Check for obfuscation attempts
            if '%' in url and url.count('%') > 5:
                spam_boost += 0.05
        
        # Limit boost
        spam_boost = min(0.3, spam_boost)
        
        # Adjust confidence
        updated_confidence = existing_confidence.copy()
        if spam_boost > 0 and "spam" in updated_confidence:
            current_spam = updated_confidence["spam"]
            updated_confidence["spam"] = min(
                0.99, 
                current_spam + spam_boost * (1 - current_spam)
            )
            updated_confidence["ham"] = 1.0 - updated_confidence["spam"]
        
        return existing_categories, updated_confidence
    
    def _get_text_content(self, msg: Message) -> str:
        """Extract text content from message."""
        parts = []
        
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() in ("text/plain", "text/html"):
                    payload = part.get_payload(decode=True)
                    if payload:
                        try:
                            charset = part.get_content_charset() or "utf-8"
                            parts.append(payload.decode(charset, errors="replace"))
                        except Exception:
                            pass
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                try:
                    charset = msg.get_content_charset() or "utf-8"
                    parts.append(payload.decode(charset, errors="replace"))
                except Exception:
                    pass
        
        return "\n".join(parts)
