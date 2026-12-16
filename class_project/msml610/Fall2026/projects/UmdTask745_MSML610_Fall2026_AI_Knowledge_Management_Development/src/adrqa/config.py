"""
Paths, the pinned corpus, runtime settings and the B0-B4 flags.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache"
CLONE_DIR = CACHE_DIR / "connector"
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
SPECS_DIR = ROOT / "specs"
GOLD_DIR = SPECS_DIR / "gold"

REPO_URL = "https://github.com/eclipse-edc/Connector.git"
SHA = "a66db8963acfecec5a7f3316115f42eaf54c0374"
RECORD_ROOT = "docs/developer/decision-records/"
RECORDS = [
    "2025-05-28-dataspace-profile-context",
    "2025-07-25-multiple-participant-identifiers",
    "2025-08-26-participant-context",
    "2025-10-15-participant-context-config",
    "2025-10-29-participant-identifiers",
    "2026-05-11-multi-profile-virtual-connector",
    "2026-09-22-per-participant-resource-ids",
    "2026-09-24-remove-atomikos",
    "2025-02-07-http-proxy-data-plane-deprecation",
    "2024-10-10-daps-deprecation",
]

load_dotenv(ROOT / ".env")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    chat_model: str | None
    embedding_model: str
    stale_warn_threshold: float
    nli_threshold: float
    nli_model: str = "cross-encoder/nli-MiniLM2-L6-H768"
    router: str = "rules"  # "model": the chat model picks graph, adr or code. "rules": rule-based router only.


def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
        chat_model=os.environ.get("OPENAI_CHAT_MODEL") or None,
        embedding_model=os.environ.get(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        stale_warn_threshold=float(os.environ.get("STALE_WARN_THRESHOLD", 15)),
        nli_threshold=float(os.environ.get("NLI_THRESHOLD", 0.5)),
        router=os.environ.get("ROUTER", "model"),
    )


@dataclass(frozen=True)
class Flags:
    use_adrs: bool
    use_links: bool
    decision_aware: bool
    verify: bool


CONFIGS = {
    "B0": Flags(False, False, False, False),
    "B1": Flags(True, False, False, False),
    "B2": Flags(True, True, False, False),
    "B3": Flags(True, True, True, False),
    "B4": Flags(True, True, True, True),
}
