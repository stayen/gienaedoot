"""
Statistics export module for gienaedoot.

Provides functionality to export classification statistics
in JSON or YAML format.
"""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, Optional
import sys


def _yaml_dump(data: Any, indent: int = 0) -> str:
    """
    Simple YAML serializer without external dependencies.
    
    Args:
        data: Data to serialize
        indent: Current indentation level
    
    Returns:
        YAML string
    """
    prefix = "  " * indent
    
    if data is None:
        return "null"
    
    if isinstance(data, bool):
        return "true" if data else "false"
    
    if isinstance(data, (int, float)):
        return str(data)
    
    if isinstance(data, str):
        # Check if string needs quoting
        if (
            not data or
            data[0] in "\"'{}[]&*!|>%@`" or
            ": " in data or
            data.startswith("- ") or
            "\n" in data or
            data in ("true", "false", "null", "yes", "no", "on", "off")
        ):
            # Quote the string
            escaped = data.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        return data
    
    if isinstance(data, dict):
        if not data:
            return "{}"
        
        lines = []
        for key, value in data.items():
            key_str = _yaml_dump(key, 0)
            
            if isinstance(value, (dict, list)) and value:
                lines.append(f"{prefix}{key_str}:")
                if isinstance(value, dict):
                    for k, v in value.items():
                        k_str = _yaml_dump(k, 0)
                        v_str = _yaml_dump(v, indent + 2)
                        if isinstance(v, (dict, list)) and v:
                            lines.append(f"{prefix}  {k_str}:")
                            lines.append(v_str)
                        else:
                            lines.append(f"{prefix}  {k_str}: {v_str}")
                else:
                    for item in value:
                        item_str = _yaml_dump(item, indent + 2)
                        lines.append(f"{prefix}  - {item_str}")
            else:
                value_str = _yaml_dump(value, indent + 1)
                lines.append(f"{prefix}{key_str}: {value_str}")
        
        return "\n".join(lines)
    
    if isinstance(data, (list, tuple)):
        if not data:
            return "[]"
        
        lines = []
        for item in data:
            item_str = _yaml_dump(item, indent + 1)
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{prefix}- ")
                # Indent the nested structure
                for line in item_str.split("\n"):
                    lines.append(f"{prefix}  {line.strip()}")
            else:
                lines.append(f"{prefix}- {item_str}")
        
        return "\n".join(lines)
    
    # Fallback
    return str(data)


try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


class StatsExporter:
    """
    Export classification statistics in various formats.
    """
    
    SUPPORTED_FORMATS = ("json", "yaml")
    
    def __init__(self, database):
        """
        Initialize exporter.
        
        Args:
            database: Database instance
        """
        self.db = database
    
    def export(
        self,
        format: str = "json",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        user_email: Optional[str] = None,
        output_stream=None
    ) -> str:
        """
        Export statistics.
        
        Args:
            format: Output format ('json' or 'yaml')
            start_date: Start of date range
            end_date: End of date range
            user_email: Optional user email filter
            output_stream: Output stream (defaults to stdout)
        
        Returns:
            Formatted statistics string
        """
        format = format.lower()
        if format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {format}. "
                f"Supported: {', '.join(self.SUPPORTED_FORMATS)}"
            )
        
        # Get statistics from database
        stats = self.db.get_statistics(
            start_date=start_date,
            end_date=end_date,
            user_email=user_email
        )
        
        # Add metadata
        stats["generated_at"] = datetime.now().isoformat()
        stats["generator"] = "gienaedoot"
        stats["version"] = "1.0.0"
        
        # Format output
        if format == "json":
            output = json.dumps(stats, indent=2, default=str)
        else:  # yaml
            if HAS_YAML:
                output = yaml.dump(
                    stats,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False
                )
            else:
                # Use simple YAML serializer
                output = _yaml_dump(stats)
        
        # Write to stream if provided
        if output_stream is not None:
            output_stream.write(output)
            output_stream.write("\n")
        
        return output
    
    @staticmethod
    def parse_date_range(date_str: str) -> datetime:
        """
        Parse date string in various formats.
        
        Supported formats:
        - YYYY-MM-DD
        - YYYY-MM-DD HH:MM:SS
        - ISO 8601 format
        
        Args:
            date_str: Date string
        
        Returns:
            Parsed datetime
        
        Raises:
            ValueError: If format is not recognized
        """
        formats = [
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S%z",
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        raise ValueError(
            f"Cannot parse date: {date_str}. "
            f"Expected format: YYYY-MM-DD"
        )


def format_stats_summary(stats: Dict[str, Any]) -> str:
    """
    Format statistics as human-readable summary.
    
    Args:
        stats: Statistics dictionary
    
    Returns:
        Formatted summary string
    """
    lines = [
        "=== Gie Nae Doot Statistics ===",
        "",
        f"Date Range: {stats['date_range']['start']} to {stats['date_range']['end']}",
        "",
        "=== Totals ===",
    ]
    
    total_classifications = stats["totals"]["classifications"]
    for cat, count in sorted(total_classifications.items()):
        lines.append(f"  {cat}: {count}")
    
    lines.append(f"  Training overrides: {stats['totals']['training_overrides']}")
    lines.append("")
    lines.append("=== Per User ===")
    
    for email, user_stats in sorted(stats["per_user"].items()):
        lines.append(f"\n  {email}:")
        for cat, count in sorted(user_stats["classifications"].items()):
            lines.append(f"    {cat}: {count}")
        lines.append(f"    Training overrides: {user_stats['training_overrides']}")
    
    return "\n".join(lines)
