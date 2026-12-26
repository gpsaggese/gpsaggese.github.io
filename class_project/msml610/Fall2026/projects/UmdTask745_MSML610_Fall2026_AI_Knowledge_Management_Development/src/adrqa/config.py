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
# The original 10 (selected; see specs/01-corpus.md) followed by 20 drawn at
# random with seed 745 for the held-out evaluation (eval/heldout/).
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
    "2022-02-14-helm-chart",
    "2022-07-28-transfer-process-new-state",
    "2022-09-23-extract-metamodel-and-autodoc",
    "2023-08-01-default-datasource",
    "2023-11-09-api-versioning",
    "2023-11-27-refactor-protocol-services",
    "2023-12-19-token-handling-refactor",
    "2024-09-24-sts-accounts-api",
    "2024-11-19-transformer-version-scheme",
    "2025-01-21-multiple-protocol-webhooks",
    "2025-01-28-async-protocol-message-processing",
    "2025-02-06-object_mutability_and_copying",
    "2025-04-25-agreement-policy-scope",
    "2025-07-09-embed-data-plane-selector",
    "2025-10-22-e2e-testing-improvements",
    "2026-01-08-inline-data-flow-manager",
    "2026-01-27-adopt-cel-expressions",
    "2026-02-10-data-plane-selector-manager-dismission",
    "2026-06-10-remove-dispatcher-registry",
    "2026-06-18-lib-module-consolidation",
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
        nli_threshold=float(os.environ.get("NLI_THRESHOLD", 0.3)),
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
