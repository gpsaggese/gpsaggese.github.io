"""Read a run folder's metadata.jsonl in any of the formats DFAR runs contain:
one JSON object (possibly pretty-printed over several lines), JSONL, or an older Python-dict repr."""
import ast
import json
from pathlib import Path


def read_metadata(folder):
    path = Path(folder) / "metadata.jsonl"
    text = path.read_text().strip()
    for candidate in (text, text.splitlines()[0] if text else ""):
        for parse in (json.loads, ast.literal_eval):
            try:
                metadata = parse(candidate)
            except (ValueError, SyntaxError):
                continue
            if isinstance(metadata, dict) and "prompt" in metadata:
                return metadata
    raise ValueError(f"Invalid metadata: {path}")