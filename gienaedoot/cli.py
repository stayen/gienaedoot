"""
Command-line interface for gienaedoot.

Provides the main entry point and argument parsing.
"""

import argparse
import sys
from datetime import datetime, timedelta
from typing import List, Optional

from . import __version__
from .classifier import BayesianClassifier
from .database import Database
from .email_parser import EmailParser
from .plugin_base import PluginManager
from .stats import StatsExporter
from .tokenizer import Tokenizer
from .utils import (
    validate_category_name,
    normalize_categories,
    check_category_conflicts,
    eprint,
    GieNaeDootError,
    ConfigurationError,
    ParseError,
)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog="gienaedoot",
        description="Gie Nae Doot - Adaptive Email Classification System",
        epilog="""
Examples:
  Basic processing:
    cat email.in | gienaedoot > email.out

  With explicit recipients:
    cat email.in | gienaedoot --user john.doe@example.com > email.out

  Training mode:
    cat email.in | gienaedoot --train --category ham --user john@example.com

  Expire old data:
    gienaedoot --expire 90 --user john@example.com

  Export statistics:
    gienaedoot --export --format yaml --range "2025-01-01" "2025-01-31"
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}"
    )
    
    # User specification
    parser.add_argument(
        "--user",
        action="append",
        dest="users",
        metavar="EMAIL",
        help="Recipient email address (can be specified multiple times). "
             "Overrides 'To' header lookup."
    )
    
    # Training mode
    parser.add_argument(
        "--train",
        action="store_true",
        help="Enable training mode. Requires --category."
    )
    
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        metavar="NAME",
        help="Category to assign (can be specified multiple times). "
             "Required with --train."
    )
    
    # Expiration
    parser.add_argument(
        "--expire",
        type=int,
        metavar="DAYS",
        help="Expire training data older than DAYS days. "
             "Default: 180 if used without value."
    )
    
    # Statistics export
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export classification statistics."
    )
    
    parser.add_argument(
        "--format",
        choices=["json", "yaml"],
        default="json",
        help="Export format (default: json)."
    )
    
    parser.add_argument(
        "--range",
        nargs=2,
        metavar=("START", "END"),
        help="Date range for export (format: YYYY-MM-DD)."
    )
    
    # Size limit
    parser.add_argument(
        "--size-limit",
        metavar="SIZE",
        help="Maximum attachment size (e.g., '200k', '13M'). "
             "Default: 20M."
    )
    
    # Plugin
    parser.add_argument(
        "--plugin",
        action="append",
        dest="plugins",
        metavar="FILE",
        help="Load classifier plugin from file (can be specified multiple times)."
    )
    
    # Database path
    parser.add_argument(
        "--database",
        metavar="PATH",
        help="Path to SQLite database file."
    )
    
    # Threshold
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (0.0-1.0). Default: 0.5."
    )
    
    # Debug/verbose
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output."
    )
    
    return parser


def process_email(
    args: argparse.Namespace,
    database: Database,
    email_parser: EmailParser,
    tokenizer: Tokenizer,
    classifier: BayesianClassifier,
    plugin_manager: PluginManager
) -> int:
    """
    Process email from stdin.
    
    Returns exit code.
    """
    # Read message
    try:
        msg = email_parser.read_message()
    except Exception as e:
        eprint(f"Error reading message: {e}")
        return 1
    
    # Get recipients
    users = args.users
    if not users:
        try:
            users = email_parser.get_recipients(msg)
        except ValueError as e:
            eprint(f"Error: {e}")
            return 1
    
    # Normalize users
    users = [u.lower() for u in users]
    
    # Compute hash
    msg_hash = email_parser.compute_hash(msg)
    existing_hash = email_parser.get_existing_hash(msg)
    
    # Check if already processed (non-training mode)
    if not args.train and existing_hash:
        if args.verbose:
            eprint(f"Message already processed: {existing_hash}")
        msg = email_parser.add_comment(msg, "already processed")
        email_parser.write_message(msg)
        return 0
    
    # Filter large attachments
    msg = email_parser.filter_large_attachments(msg)
    
    # Tokenize
    tokens = tokenizer.tokenize_message(msg)
    
    if args.verbose:
        eprint(f"Extracted {len(tokens)} tokens")
    
    # Training mode
    if args.train:
        if not args.categories:
            eprint("Error: --train requires --category")
            return 1
        
        # Validate categories
        categories = normalize_categories(args.categories)
        for cat in categories:
            if not validate_category_name(cat):
                eprint(f"Error: Invalid category name: {cat} (must be alphanumeric)")
                return 1
        
        conflict = check_category_conflicts(categories)
        if conflict:
            eprint(f"Error: {conflict}")
            return 1
        
        # Train for each user
        for user in users:
            user_id = database.get_or_create_user(user)
            
            classifier.train(
                tokens=tokens,
                user_id=user_id,
                categories=categories,
                msg_hash=msg_hash,
                untrain_previous=True
            )
            
            # Train plugins
            plugin_manager.train(msg, tokens, categories)
            
            # Log classification
            database.log_classification(
                user_id=user_id,
                msg_hash=msg_hash,
                categories=categories,
                confidence={cat: 1.0 for cat in categories},
                is_training=True
            )
            
            if args.verbose:
                eprint(f"Trained {user} with categories: {', '.join(categories)}")
        
        # Add headers and output
        msg = email_parser.add_headers(
            msg,
            categories=categories,
            confidence={cat: 1.0 for cat in categories},
            msg_hash=msg_hash
        )
        email_parser.write_message(msg)
        return 0
    
    # Classification mode
    all_categories: List[str] = []
    all_confidence: dict = {}
    
    for user in users:
        user_id = database.get_or_create_user(user)
        
        # Classify with Bayesian classifier
        categories, confidence = classifier.classify(tokens, user_id)
        
        # Run plugins
        categories, confidence = plugin_manager.classify(
            msg, tokens, categories, confidence
        )
        
        # Log classification
        database.log_classification(
            user_id=user_id,
            msg_hash=msg_hash,
            categories=categories,
            confidence=confidence,
            is_training=False
        )
        
        # Store message
        database.store_message(
            msg_hash=msg_hash,
            user_id=user_id,
            categories=categories,
            is_trained=False
        )
        
        if args.verbose:
            eprint(f"Classified for {user}: {', '.join(categories)}")
            for cat, prob in sorted(confidence.items()):
                eprint(f"  {cat}: {prob:.4f}")
        
        # Merge results (use highest confidence for each category)
        for cat in categories:
            if cat not in all_categories:
                all_categories.append(cat)
        
        for cat, prob in confidence.items():
            if cat not in all_confidence or prob > all_confidence[cat]:
                all_confidence[cat] = prob
    
    # Add headers
    msg = email_parser.add_headers(
        msg,
        categories=all_categories,
        confidence=all_confidence,
        msg_hash=msg_hash
    )
    
    email_parser.write_message(msg)
    return 0


def run_expire(
    args: argparse.Namespace,
    database: Database
) -> int:
    """
    Run expiration mode.
    
    Returns exit code.
    """
    days = args.expire if args.expire else 180
    user = args.users[0] if args.users else None
    
    count = database.expire_old_messages(days, user)
    
    if args.verbose:
        scope = f"for {user}" if user else "globally"
        print(f"Expired {count} messages older than {days} days {scope}")
    
    return 0


def run_export(
    args: argparse.Namespace,
    database: Database
) -> int:
    """
    Run statistics export mode.
    
    Returns exit code.
    """
    exporter = StatsExporter(database)
    
    # Parse date range
    start_date = None
    end_date = None
    
    if args.range:
        try:
            start_date = exporter.parse_date_range(args.range[0])
            end_date = exporter.parse_date_range(args.range[1])
            # Set end date to end of day
            end_date = end_date.replace(hour=23, minute=59, second=59)
        except ValueError as e:
            eprint(f"Error parsing date range: {e}")
            return 1
    
    user = args.users[0] if args.users else None
    
    try:
        exporter.export(
            format=args.format,
            start_date=start_date,
            end_date=end_date,
            user_email=user,
            output_stream=sys.stdout
        )
    except Exception as e:
        eprint(f"Error exporting statistics: {e}")
        return 1
    
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """
    Main entry point.
    
    Args:
        argv: Command line arguments (defaults to sys.argv[1:])
    
    Returns:
        Exit code
    """
    parser = create_parser()
    args = parser.parse_args(argv)
    
    # Validate arguments
    if args.train and not args.categories:
        parser.error("--train requires at least one --category")
    
    if args.categories and not args.train:
        parser.error("--category requires --train")
    
    # Initialize components
    try:
        database = Database(args.database)
    except Exception as e:
        eprint(f"Error initializing database: {e}")
        return 1
    
    # Parse size limit
    size_limit = None
    if args.size_limit:
        try:
            size_limit = EmailParser.parse_size_limit(args.size_limit)
        except ValueError as e:
            eprint(f"Error parsing size limit: {e}")
            return 1
    
    email_parser = EmailParser(size_limit=size_limit)
    tokenizer = Tokenizer()
    classifier = BayesianClassifier(
        database=database,
        tokenizer=tokenizer,
        threshold=args.threshold
    )
    
    # Load plugins
    plugin_manager = PluginManager()
    if args.plugins:
        for plugin_path in args.plugins:
            try:
                plugin = plugin_manager.load_plugin_from_file(plugin_path)
                if args.verbose:
                    eprint(f"Loaded plugin: {plugin.name} v{plugin.version}")
            except Exception as e:
                eprint(f"Error loading plugin {plugin_path}: {e}")
                return 1
    
    # Determine mode and execute
    try:
        if args.expire is not None:
            return run_expire(args, database)
        
        if args.export:
            return run_export(args, database)
        
        # Default: process email
        return process_email(
            args=args,
            database=database,
            email_parser=email_parser,
            tokenizer=tokenizer,
            classifier=classifier,
            plugin_manager=plugin_manager
        )
    
    except GieNaeDootError as e:
        eprint(f"Error: {e}")
        return 1
    except KeyboardInterrupt:
        eprint("\nInterrupted")
        return 130
    except BrokenPipeError:
        # Handle broken pipe (e.g., piping to head)
        return 0
    except Exception as e:
        eprint(f"Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
