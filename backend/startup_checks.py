"""
SVEL Startup Checks
===================
Validate core subsystems (LLM routing, memory/provenance, configuration)
cleanly in both online (BYOK) and offline/verification-only modes.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path when executed as a standalone script
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.llm_manager import LLMManager
from backend.memory.memory_manager import get_memory_manager

logger = logging.getLogger("svel.startup_checks")


def check_llm(allow_offline: bool = True) -> bool:
    """Check LLMManager initialization and health without failing offline boot."""
    logger.info("Checking SVEL LLM Manager...")
    try:
        llm = LLMManager()
        health = llm.health()
        logger.info("LLM Health: %s", health)
        status = str(health.get("status", "unknown")).lower()
        if status == "ok":
            logger.info("LLM Manager active with configured provider(s).")
            return True
        if allow_offline and status in {"degraded", "unconfigured", "offline", "no_keys"}:
            logger.info("LLM Manager in offline/unconfigured mode (%s); verification-only features ready.", status)
            return True
        return False
    except Exception as e:
        logger.error("LLM Manager check failed: %s", e)
        return False


def check_memory() -> bool:
    """Check MemoryManager and local provenance/vectorstore initialization."""
    logger.info("Checking SVEL Memory Manager...")
    try:
        mem = get_memory_manager()
        health = mem.health()
        logger.info("Memory Health: %s", health)
        if health.get("status") != "ok":
            logger.warning("Memory Manager degraded: %s", health)
        logger.info("Memory Manager responsive.")
        return True
    except Exception as e:
        logger.error("Memory Manager check failed: %s", e)
        return False


def run_startup_checks(allow_offline: bool = True) -> Dict[str, Any]:
    """Run all SVEL startup checks and return a structured report."""
    offline_flag = os.environ.get("SVEL_OFFLINE_TESTS", os.environ.get("ULTRON_OFFLINE_TESTS", "0")) == "1"
    llm_ok = check_llm(allow_offline=allow_offline or offline_flag)
    mem_ok = check_memory()
    return {
        "llm_ok": llm_ok,
        "memory_ok": mem_ok,
        "all_ok": llm_ok and mem_ok,
    }


def main() -> int:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=os.getenv("SVEL_LOG_LEVEL", os.getenv("BEAST_LOG_LEVEL", "INFO")),
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        )
    logger.info("=" * 60)
    logger.info("Starting SVEL Startup Checks...")
    logger.info("=" * 60)

    report = run_startup_checks(allow_offline=True)

    logger.info("=" * 60)
    if report["all_ok"]:
        logger.info("ALL SVEL CORE SYSTEMS RESPONSIVE")
        logger.info("=" * 60)
        return 0
    logger.error("SOME SVEL SYSTEM CHECKS FAILED")
    logger.info("=" * 60)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
