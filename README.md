# Gie Nae Doot

**Adaptive Email Classification System using Recursive Bayesian Estimation**

Gie Nae Doot is a Python-based email spam filter inspired by the defunct [DSPAM](https://en.wikipedia.org/wiki/DSPAM) project. It uses Naive Bayes classification with per-user training to provide personalized email filtering.

## Name

"Gie nae doot" is Scots for "Have no doubt".

## Features

- **Bayesian Classification**: Uses Naive Bayes with Laplace smoothing for accurate spam detection
- **Per-User Training**: Each recipient has their own training data for personalized filtering
- **Pipeline Mode**: Works as a Unix filter (stdin/stdout) for easy mail server integration
- **Multi-Category Support**: 
  - Mutually exclusive `spam`/`ham` classification
  - Arbitrary additional categories (e.g., `news`, `social`, `work`)
- **Training Mode**: Correct misclassifications to improve accuracy
- **Plugin Architecture**: Extend classification with custom plugins
- **Statistics Export**: Export classification stats in JSON or YAML format
- **Attachment Filtering**: Skip large attachments during tokenization
- **SQLite Storage**: Lightweight, bundled database with no external dependencies

## Requirements

- Python 3.10 or higher
- No external dependencies for core functionality
- Optional: PyYAML for YAML export format

## Installation

```bash
# From source
pip install .

# With YAML support
pip install .[yaml]

# Development installation
pip install -e .[dev]
```

## Usage

### Basic Processing

Process an email, classifying based on recipients in the `To` header:

```bash
cat email.in | gienaedoot > email.out
```

### Specify Recipients

Override recipient detection:

```bash
cat email.in | gienaedoot --user john.doe@example.com --user jane.doe@example.com > email.out
```

### Training Mode

Train the classifier when it makes a mistake:

```bash
# Mark as ham (not spam)
cat email.in | gienaedoot --train --category ham --user john.doe@example.com > /dev/null

# Mark as spam
cat email.in | gienaedoot --train --category spam --user john.doe@example.com > /dev/null

# Multiple categories (spam/ham + auxiliary)
cat email.in | gienaedoot --train --category ham --category newsletter --user john.doe@example.com > /dev/null
```

### Database Maintenance

Expire old training data:

```bash
# Expire data older than 75 days for specific user
gienaedoot --expire 75 --user john.doe@example.com

# Global cleanup (all users), default 180 days
gienaedoot --expire 180
```

### Statistics Export

Export classification statistics:

```bash
# Export as JSON (last 7 days by default)
gienaedoot --export --format json > stats.json

# Export as YAML for specific date range
gienaedoot --export --format yaml --range "2025-01-01" "2025-01-31" > stats.yaml

# Filter by user
gienaedoot --export --format json --user john.doe@example.com > user_stats.json
```

## Custom Headers

Gie Nae Doot adds the following headers to processed emails:

| Header | Description |
|--------|-------------|
| `X-GieNaeDoot-Category` | Comma-separated list of assigned categories |
| `X-GieNaeDoot-Confidence` | Category confidence scores (e.g., `spam:0.95, ham:0.05`) |
| `X-GieNaeDoot-Hash` | Unique message identifier for tracking |
| `X-GieNaeDoot-Comment` | Additional notes (e.g., "already processed") |

## Command-Line Options

```
usage: gienaedoot [-h] [--version] [--user EMAIL] [--train]
                  [--category NAME] [--expire DAYS] [--export]
                  [--format {json,yaml}] [--range START END]
                  [--size-limit SIZE] [--plugin FILE]
                  [--database PATH] [--threshold FLOAT]
                  [--verbose]

Options:
  --user EMAIL        Recipient email (can repeat)
  --train             Enable training mode
  --category NAME     Category to assign (requires --train)
  --expire DAYS       Expire old training data
  --export            Export statistics
  --format {json,yaml}  Export format (default: json)
  --range START END   Date range for export (YYYY-MM-DD)
  --size-limit SIZE   Max attachment size (e.g., 200k, 13M)
  --plugin FILE       Load classifier plugin
  --database PATH     SQLite database path
  --threshold FLOAT   Classification threshold (0.0-1.0)
  --verbose, -v       Enable verbose output
```

## Plugin Development

Create custom plugins to extend classification:

```python
from gienaedoot.plugins import ClassifierPlugin

class MyPlugin(ClassifierPlugin):
    name = "my_plugin"
    version = "1.0.0"
    description = "Custom classification logic"
    priority = 150  # Higher = runs first
    
    def classify(self, msg, tokens, existing_categories, existing_confidence):
        # Your classification logic here
        updated_confidence = existing_confidence.copy()
        # Modify confidence scores...
        return existing_categories, updated_confidence
```

Load plugins at runtime:

```bash
gienaedoot --plugin /path/to/my_plugin.py < email.in > email.out
```

## Mail Server Integration

### Postfix

Add to `/etc/postfix/main.cf`:

```
content_filter = gienaedoot:
```

In `/etc/postfix/master.cf`:

```
gienaedoot unix - n n - - pipe
  flags=Rq user=filter argv=/usr/local/bin/gienaedoot --user ${recipient}
```

### Procmail

In `.procmailrc`:

```
:0 fw
| /usr/local/bin/gienaedoot

:0:
* ^X-GieNaeDoot-Category:.*spam
$HOME/Mail/spam
```

## How It Works

1. **Tokenization**: Email headers and body are parsed into tokens (words, URLs, email addresses)
2. **Classification**: Each token's spam/ham probability is calculated using Bayes' theorem
3. **Combination**: Individual probabilities are combined using Robinson's geometric mean
4. **Decision**: If combined spam probability exceeds threshold (default 0.5), message is marked as spam

The classifier improves over time as you train it with correctly classified messages.

## Database Location

By default, the SQLite database is stored at:

```
~/.gienaedoot/gienaedoot.db
```

Override with `--database /path/to/db.sqlite`

## License

MIT License - See LICENSE file for details.

## Acknowledgments

Inspired by [DSPAM](https://en.wikipedia.org/wiki/DSPAM), the pioneering statistical spam filter created by Jonathan Zdziarski.

## Etymology

"Gie Nae Doot" is Scots dialect for "Give No Doubt" - reflecting the classifier's goal of confident, accurate email classification.
