"""
Bayesian classifier module implementing recursive Bayesian estimation.

Uses a Naive Bayes approach with Laplace smoothing for spam/ham
and auxiliary category classification.
"""

import math
from typing import Dict, List, Optional, Tuple
from .database import Database
from .tokenizer import Tokenizer


class BayesianClassifier:
    """
    Recursive Bayesian classifier for email categorization.
    
    Implements Naive Bayes with:
    - Laplace (add-one) smoothing to handle unseen tokens
    - Robinson's method for combining probabilities
    - Support for multiple categories (spam/ham mutually exclusive, others can mix)
    """
    
    # Default classification threshold
    SPAM_THRESHOLD = 0.5
    
    # Minimum number of training messages before reliable classification
    MIN_TRAINING_MESSAGES = 5
    
    # Laplace smoothing factor
    SMOOTHING_FACTOR = 1.0
    
    # Prior probability for new/unseen tokens
    UNKNOWN_TOKEN_PROBABILITY = 0.4
    
    # Number of most significant tokens to use
    MAX_SIGNIFICANT_TOKENS = 150
    
    def __init__(
        self,
        database: Database,
        tokenizer: Optional[Tokenizer] = None,
        threshold: float = 0.5,
    ):
        """
        Initialize classifier.
        
        Args:
            database: Database instance for token storage
            tokenizer: Tokenizer instance (creates default if None)
            threshold: Classification threshold (0.0-1.0)
        """
        self.db = database
        self.tokenizer = tokenizer or Tokenizer()
        self.threshold = threshold
    
    def classify(
        self,
        tokens: List[str],
        user_id: int
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Classify a message based on tokens.
        
        Args:
            tokens: List of tokens from the message
            user_id: User ID for per-user statistics
        
        Returns:
            Tuple of (assigned_categories, confidence_dict)
        """
        if not tokens:
            return ["ham"], {"ham": 0.5, "spam": 0.5}
        
        # Get message counts per category
        msg_counts = self.db.get_message_counts(user_id)
        
        # If not enough training data, default to ham
        total_messages = sum(msg_counts.values())
        if total_messages < self.MIN_TRAINING_MESSAGES:
            return ["ham"], {"ham": 0.5, "spam": 0.5}
        
        # Get all categories
        categories = self.db.get_all_categories()
        
        # Get token statistics
        unique_tokens = list(set(tokens))
        token_stats = self.db.get_token_stats(user_id, unique_tokens)
        
        # Calculate probability for each category
        probabilities: Dict[str, float] = {}
        
        for category in categories:
            cat_name = category["name"]
            cat_msg_count = msg_counts.get(cat_name, 0)
            
            if cat_msg_count == 0:
                probabilities[cat_name] = 0.0
                continue
            
            prob = self._calculate_category_probability(
                tokens=unique_tokens,
                token_stats=token_stats,
                category=cat_name,
                category_msg_count=cat_msg_count,
                total_msg_count=total_messages
            )
            probabilities[cat_name] = prob
        
        # Determine assigned categories
        assigned = self._determine_categories(probabilities, categories)
        
        return assigned, probabilities
    
    def _calculate_category_probability(
        self,
        tokens: List[str],
        token_stats: Dict[str, Dict[str, int]],
        category: str,
        category_msg_count: int,
        total_msg_count: int
    ) -> float:
        """
        Calculate probability of a category given tokens.
        
        Uses Robinson's method for combining individual token probabilities
        with chi-square approximation.
        """
        # Prior probability P(category)
        prior = category_msg_count / total_msg_count
        
        # Calculate spamicity for each token
        token_probabilities: List[Tuple[str, float]] = []
        
        for token in tokens:
            stats = token_stats.get(token, {})
            token_in_cat = stats.get(category, 0)
            token_total = sum(stats.values())
            
            if token_total == 0:
                # Unknown token - use neutral probability
                prob = self.UNKNOWN_TOKEN_PROBABILITY
            else:
                # Laplace smoothing
                # P(token|category) = (count + k) / (total + k*num_categories)
                prob = (token_in_cat + self.SMOOTHING_FACTOR) / (
                    token_total + 2 * self.SMOOTHING_FACTOR
                )
            
            # Calculate significance (distance from 0.5)
            significance = abs(0.5 - prob)
            token_probabilities.append((token, prob, significance))
        
        # Sort by significance and take top N
        token_probabilities.sort(key=lambda x: x[2], reverse=True)
        significant_tokens = token_probabilities[:self.MAX_SIGNIFICANT_TOKENS]
        
        if not significant_tokens:
            return prior
        
        # Robinson's geometric mean combination
        # Instead of simple product (which underflows), use log space
        log_prod_p = 0.0
        log_prod_1mp = 0.0
        
        for _, prob, _ in significant_tokens:
            # Clamp probability to avoid log(0)
            prob = max(0.0001, min(0.9999, prob))
            log_prod_p += math.log(prob)
            log_prod_1mp += math.log(1.0 - prob)
        
        n = len(significant_tokens)
        
        # Robinson's formula: S = 1 - (1 + (P^(1/n)) / ((1-P)^(1/n)))^(-1)
        # Equivalent to: S = P^(1/n) / (P^(1/n) + (1-P)^(1/n))
        
        # Compute geometric means in log space
        log_geo_p = log_prod_p / n
        log_geo_1mp = log_prod_1mp / n
        
        # Convert back and combine
        # Use log-sum-exp trick for numerical stability
        max_log = max(log_geo_p, log_geo_1mp)
        
        geo_p = math.exp(log_geo_p - max_log)
        geo_1mp = math.exp(log_geo_1mp - max_log)
        
        # Final probability
        combined = geo_p / (geo_p + geo_1mp)
        
        return combined
    
    def _determine_categories(
        self,
        probabilities: Dict[str, float],
        categories: List[Dict]
    ) -> List[str]:
        """
        Determine which categories to assign based on probabilities.
        
        Handles mutual exclusivity between spam and ham.
        """
        assigned: List[str] = []
        
        # Handle spam/ham first (mutually exclusive)
        spam_prob = probabilities.get("spam", 0.0)
        ham_prob = probabilities.get("ham", 0.0)
        
        if spam_prob > self.threshold and spam_prob > ham_prob:
            assigned.append("spam")
        else:
            assigned.append("ham")
        
        # Handle other categories
        for cat in categories:
            cat_name = cat["name"]
            if cat_name in ("spam", "ham"):
                continue
            
            prob = probabilities.get(cat_name, 0.0)
            if prob > self.threshold:
                assigned.append(cat_name)
        
        return assigned
    
    def train(
        self,
        tokens: List[str],
        user_id: int,
        categories: List[str],
        msg_hash: str,
        untrain_previous: bool = True
    ) -> None:
        """
        Train the classifier with a message.
        
        Args:
            tokens: List of tokens from the message
            user_id: User ID
            categories: Categories to assign
            msg_hash: Message hash for tracking
            untrain_previous: Whether to untrain previous classification
        """
        if not tokens:
            return
        
        # Normalize categories
        categories = [c.lower() for c in categories]
        
        # Handle mutual exclusivity
        if "spam" in categories and "ham" in categories:
            raise ValueError("Cannot assign both 'spam' and 'ham' categories")
        
        # Check if we need to untrain previous classification
        if untrain_previous:
            existing = self.db.get_message_by_hash(msg_hash)
            if existing:
                import json
                old_categories = json.loads(existing["categories"])
                self._untrain(tokens, user_id, old_categories)
        
        # Train with new categories
        unique_tokens = list(set(tokens))
        
        for category in categories:
            cat_id = self.db.get_or_create_category(
                category,
                is_exclusive=(category in ("spam", "ham"))
            )
            self.db.update_token_stats(user_id, cat_id, unique_tokens, increment=1)
            self.db.update_message_count(user_id, cat_id, increment=1)
        
        # Store message
        self.db.store_message(msg_hash, user_id, categories, is_trained=True)
    
    def _untrain(
        self,
        tokens: List[str],
        user_id: int,
        categories: List[str]
    ) -> None:
        """
        Remove training data for a message.
        
        Args:
            tokens: List of tokens from the message
            user_id: User ID
            categories: Previously assigned categories
        """
        unique_tokens = list(set(tokens))
        
        for category in categories:
            cat_id = self.db.get_or_create_category(category)
            self.db.update_token_stats(user_id, cat_id, unique_tokens, increment=-1)
            self.db.update_message_count(user_id, cat_id, increment=-1)
    
    def get_token_analysis(
        self,
        tokens: List[str],
        user_id: int,
        top_n: int = 20
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get analysis of most significant tokens.
        
        Useful for debugging and understanding classifications.
        
        Args:
            tokens: List of tokens
            user_id: User ID
            top_n: Number of top tokens to return per category
        
        Returns:
            Dict mapping category -> [(token, probability), ...]
        """
        token_stats = self.db.get_token_stats(user_id, list(set(tokens)))
        categories = self.db.get_all_categories()
        
        result: Dict[str, List[Tuple[str, float]]] = {}
        
        for cat in categories:
            cat_name = cat["name"]
            token_probs: List[Tuple[str, float, float]] = []
            
            for token in tokens:
                stats = token_stats.get(token, {})
                token_in_cat = stats.get(cat_name, 0)
                token_total = sum(stats.values())
                
                if token_total > 0:
                    prob = (token_in_cat + self.SMOOTHING_FACTOR) / (
                        token_total + 2 * self.SMOOTHING_FACTOR
                    )
                    significance = abs(0.5 - prob)
                    token_probs.append((token, prob, significance))
            
            # Sort by significance
            token_probs.sort(key=lambda x: x[2], reverse=True)
            result[cat_name] = [(t, p) for t, p, _ in token_probs[:top_n]]
        
        return result
