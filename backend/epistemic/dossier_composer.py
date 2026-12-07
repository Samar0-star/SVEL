"""
Epistemic Dossier Composer
==========================
Deterministic compilation of verified empirical audit dossiers (Markdown & JSON)
grounded directly in measured metrics and falsification outcomes.
"""

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional


class EpistemicDossierGenerator:
    """Renders structured audit dossiers directly from verified empirical dicts."""

    def generate(
        self,
        session_id: str,
        mission_name: str,
        findings: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        findings = findings or []
        metadata = metadata or {}
        payload = {
            "session_id": session_id,
            "mission_name": mission_name,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "findings": findings,
            "metadata": metadata,
        }
        canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

        lines = [
            f"# Verified Epistemic Audit Dossier: {mission_name}",
            "",
            f"- **Session ID**: `{session_id}`",
            f"- **Generated (UTC)**: `{payload['generated_at_utc']}`",
            f"- **Canonical SHA-256**: `{payload['payload_sha256']}`",
            "",
            "## Empirical Outcomes",
            "",
        ]
        if not findings:
            lines.append("No findings recorded.")
        else:
            for item in findings:
                fid = item.get("id", "claim")
                verdict = item.get("verdict", "RECORDED")
                summary = item.get("summary", "")
                lines.append(f"### `{fid}` — `{verdict}`")
                if summary:
                    lines.append(f"{summary}")
                metrics = item.get("metrics")
                if isinstance(metrics, dict) and metrics:
                    lines.append("")
                    for mk, mv in metrics.items():
                        lines.append(f"- `{mk}`: `{mv}`")
                lines.append("")

        payload["markdown"] = "\n".join(lines)
        return payload


_DOSSIER_GENERATOR: Optional[EpistemicDossierGenerator] = None


def get_epistemic_dossier_generator() -> EpistemicDossierGenerator:
    global _DOSSIER_GENERATOR
    if _DOSSIER_GENERATOR is None:
        _DOSSIER_GENERATOR = EpistemicDossierGenerator()
    return _DOSSIER_GENERATOR


def generate_discovery_dossier(
    session_id: str,
    mission_name: str,
    findings: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return get_epistemic_dossier_generator().generate(
        session_id=session_id,
        mission_name=mission_name,
        findings=findings,
        metadata=metadata,
    )


class EpistemicDossierComposer:
    """
    High-level facade for composing verified epistemic dossiers.
    """
    def __init__(self, mission_id: str = "default_mission", title: str = "Epistemic Dossier"):
        self.mission_id = mission_id
        self.title = title
        self.generator = get_epistemic_dossier_generator()

    def compose(self, **kwargs):
        return generate_discovery_dossier(
            session_id=self.mission_id,
            mission_name=self.title,
            **kwargs
        )


__all__ = [
    "EpistemicDossierComposer",
    "EpistemicDossierGenerator",
    "get_epistemic_dossier_generator",
    "generate_discovery_dossier",
]
