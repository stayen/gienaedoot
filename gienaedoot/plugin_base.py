"""
Plugin architecture for gienaedoot.

Provides extensibility for custom classification strategies.
Plugins can augment or override the default Bayesian classifier.
"""

import importlib.util
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, Any
from email.message import Message


class ClassifierPlugin(ABC):
    """
    Abstract base class for classifier plugins.
    
    Plugins can implement custom classification logic that
    augments or replaces the default Bayesian classifier.
    """
    
    # Plugin name (override in subclass)
    name: str = "base_plugin"
    
    # Plugin version
    version: str = "1.0.0"
    
    # Plugin description
    description: str = "Base classifier plugin"
    
    # Priority (higher = runs first)
    priority: int = 100
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize plugin with optional configuration.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
    
    @abstractmethod
    def classify(
        self,
        msg: Message,
        tokens: List[str],
        existing_categories: List[str],
        existing_confidence: Dict[str, float]
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Classify a message.
        
        Args:
            msg: Email message
            tokens: Extracted tokens
            existing_categories: Categories from previous classifiers
            existing_confidence: Confidence from previous classifiers
        
        Returns:
            Tuple of (updated_categories, updated_confidence)
        """
        pass
    
    def train(
        self,
        msg: Message,
        tokens: List[str],
        categories: List[str]
    ) -> None:
        """
        Train the plugin with a message.
        
        Override this method if your plugin needs training.
        
        Args:
            msg: Email message
            tokens: Extracted tokens
            categories: Assigned categories
        """
        pass
    
    def on_load(self) -> None:
        """Called when plugin is loaded."""
        pass
    
    def on_unload(self) -> None:
        """Called when plugin is unloaded."""
        pass


class HeaderPlugin(ClassifierPlugin):
    """
    Example plugin that classifies based on email headers.
    
    Checks for suspicious header patterns commonly found in spam.
    """
    
    name = "header_analyzer"
    version = "1.0.0"
    description = "Analyzes email headers for spam indicators"
    priority = 200
    
    # Header patterns that indicate spam
    SPAM_INDICATORS = [
        ("X-Priority", "1", 0.1),  # High priority often used by spam
        ("X-MSMail-Priority", "High", 0.1),
        ("Precedence", "bulk", 0.15),
        ("X-Spam-Status", "Yes", 0.9),
    ]
    
    def classify(
        self,
        msg: Message,
        tokens: List[str],
        existing_categories: List[str],
        existing_confidence: Dict[str, float]
    ) -> Tuple[List[str], Dict[str, float]]:
        """Analyze headers and adjust spam probability."""
        spam_boost = 0.0
        
        for header, value, boost in self.SPAM_INDICATORS:
            header_value = msg.get(header, "")
            if value.lower() in str(header_value).lower():
                spam_boost += boost
        
        # Check for missing/suspicious headers
        if not msg.get("Message-ID"):
            spam_boost += 0.05
        
        if not msg.get("Date"):
            spam_boost += 0.05
        
        # Adjust confidence
        updated_confidence = existing_confidence.copy()
        if "spam" in updated_confidence:
            # Apply boost with diminishing returns
            current_spam = updated_confidence["spam"]
            updated_confidence["spam"] = min(0.99, current_spam + spam_boost * (1 - current_spam))
            updated_confidence["ham"] = 1.0 - updated_confidence["spam"]
        
        return existing_categories, updated_confidence


class PluginManager:
    """
    Manager for loading and running classifier plugins.
    """
    
    def __init__(self):
        """Initialize plugin manager."""
        self._plugins: List[ClassifierPlugin] = []
        self._plugin_classes: Dict[str, Type[ClassifierPlugin]] = {}
    
    def load_plugin_from_file(self, filepath: str) -> Optional[ClassifierPlugin]:
        """
        Load a plugin from a Python file.
        
        Args:
            filepath: Path to plugin file
        
        Returns:
            Plugin instance or None if loading failed
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Plugin file not found: {filepath}")
        
        # Load module
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load plugin spec: {filepath}")
        
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Find plugin classes
        plugin_class = None
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type) and
                issubclass(attr, ClassifierPlugin) and
                attr is not ClassifierPlugin
            ):
                plugin_class = attr
                break
        
        if plugin_class is None:
            raise ValueError(f"No plugin class found in: {filepath}")
        
        # Instantiate and register
        plugin = plugin_class()
        self.register_plugin(plugin)
        
        return plugin
    
    def register_plugin(self, plugin: ClassifierPlugin) -> None:
        """
        Register a plugin instance.
        
        Args:
            plugin: Plugin instance
        """
        plugin.on_load()
        self._plugins.append(plugin)
        self._plugin_classes[plugin.name] = type(plugin)
        
        # Sort by priority (higher first)
        self._plugins.sort(key=lambda p: p.priority, reverse=True)
    
    def unregister_plugin(self, name: str) -> bool:
        """
        Unregister a plugin by name.
        
        Args:
            name: Plugin name
        
        Returns:
            True if plugin was found and unregistered
        """
        for i, plugin in enumerate(self._plugins):
            if plugin.name == name:
                plugin.on_unload()
                del self._plugins[i]
                del self._plugin_classes[name]
                return True
        return False
    
    def get_plugin(self, name: str) -> Optional[ClassifierPlugin]:
        """
        Get plugin by name.
        
        Args:
            name: Plugin name
        
        Returns:
            Plugin instance or None
        """
        for plugin in self._plugins:
            if plugin.name == name:
                return plugin
        return None
    
    def classify(
        self,
        msg: Message,
        tokens: List[str],
        categories: List[str],
        confidence: Dict[str, float]
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Run all plugins to classify a message.
        
        Plugins run in priority order, each receiving the
        output of the previous plugin.
        
        Args:
            msg: Email message
            tokens: Extracted tokens
            categories: Initial categories
            confidence: Initial confidence
        
        Returns:
            Final (categories, confidence) tuple
        """
        current_categories = categories
        current_confidence = confidence
        
        for plugin in self._plugins:
            try:
                current_categories, current_confidence = plugin.classify(
                    msg,
                    tokens,
                    current_categories,
                    current_confidence
                )
            except Exception as e:
                # Log but don't fail on plugin errors
                print(f"Plugin {plugin.name} error: {e}", file=__import__("sys").stderr)
        
        return current_categories, current_confidence
    
    def train(
        self,
        msg: Message,
        tokens: List[str],
        categories: List[str]
    ) -> None:
        """
        Train all plugins with a message.
        
        Args:
            msg: Email message
            tokens: Extracted tokens
            categories: Assigned categories
        """
        for plugin in self._plugins:
            try:
                plugin.train(msg, tokens, categories)
            except Exception as e:
                print(f"Plugin {plugin.name} training error: {e}", 
                      file=__import__("sys").stderr)
    
    @property
    def plugins(self) -> List[ClassifierPlugin]:
        """Get list of loaded plugins."""
        return self._plugins.copy()
