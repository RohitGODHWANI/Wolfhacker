"""Agent: deterministic policy on score, mode and reversibility. No LLM decides actions."""

import json
import os
import time
from data_contract import Detect, Decision

LOW_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.70
AUTO_THRESHOLD = 0.90

DECISION_LOG_PATH = "data/decisions.jsonl"


def make_decision(detect: Detect, mode: str = "suggest") -> Decision:
    """
    Deterministic policy:
    - score < LOW_THRESHOLD → allow
    - score >= AUTO_THRESHOLD and mode == "auto" and action is reversible → auto-quarantine
    - score >= HIGH_THRESHOLD → quarantine (pending human approval unless auto)
    - otherwise → escalate to human
    """
    score = detect.score
    evidence = []

    for sig in detect.signals:
        evidence.append(sig.detail)
    for feat in detect.top_features[:3]:
        if feat.weight > 0:
            evidence.append(f"Suspicious word: '{feat.token}' (weight {feat.weight})")

    if score < LOW_THRESHOLD:
        action = "allow"
        confidence = 1.0 - score
        rationale = f"Score {score:.2f} below threshold {LOW_THRESHOLD}; email appears legitimate."
        status = "auto" if mode == "auto" else "approved"
    elif score >= AUTO_THRESHOLD and mode == "auto":
        action = "quarantine"
        confidence = score
        rationale = f"Score {score:.2f} above auto threshold {AUTO_THRESHOLD}; quarantine is reversible."
        status = "auto"
    elif score >= HIGH_THRESHOLD:
        action = "quarantine"
        confidence = score
        if mode == "auto":
            rationale = f"Score {score:.2f} above high threshold {HIGH_THRESHOLD}; auto-quarantined."
            status = "auto"
        elif mode == "approve":
            rationale = f"Score {score:.2f} above high threshold {HIGH_THRESHOLD}; awaiting analyst approval."
            status = "pending"
        else:
            rationale = f"Score {score:.2f} above high threshold {HIGH_THRESHOLD}; suggested for quarantine."
            status = "pending"
    else:
        action = "escalate"
        confidence = 1.0 - abs(score - 0.5)
        if mode == "auto":
            rationale = f"Score {score:.2f} in grey zone ({LOW_THRESHOLD}-{HIGH_THRESHOLD}); escalating to analyst."
            status = "pending"
        elif mode == "approve":
            rationale = f"Score {score:.2f} in grey zone; awaiting analyst review."
            status = "pending"
        else:
            rationale = f"Score {score:.2f} in grey zone; suggested for analyst review."
            status = "pending"

    return Decision(
        email_id=detect.email_id,
        action=action,
        confidence=round(confidence, 4),
        mode=mode,
        rationale=rationale,
        evidence=evidence,
        status=status,
        ts=time.time(),
    )


def override_decision(decision: Decision, new_action: str, reason: str = "") -> Decision:
    """Human override: log it as overridden."""
    return Decision(
        email_id=decision.email_id,
        action=new_action,
        confidence=decision.confidence,
        mode=decision.mode,
        rationale=f"Overridden: {reason}" if reason else f"Overridden from {decision.action} to {new_action}",
        evidence=decision.evidence,
        status="overridden",
        ts=time.time(),
    )


def log_decision(decision: Decision, path: str = DECISION_LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(decision.to_jsonl() + "\n")


def load_decisions(path: str = DECISION_LOG_PATH) -> list[Decision]:
    if not os.path.exists(path):
        return []
    decisions = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                decisions.append(Decision.from_dict(json.loads(line)))
    return decisions
