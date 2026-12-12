"""Data contract: the three record types every module reads and writes."""

from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json
import time


@dataclass
class Email:
    id: str
    org: str  # "bank", "health", "university"
    sender: str
    display_name: str
    subject: str
    body: str
    urls: List[str] = field(default_factory=list)
    label: str = "ham"  # "phish" or "ham"

    def to_dict(self):
        return asdict(self)


@dataclass
class Signal:
    name: str
    detail: str


@dataclass
class TopFeature:
    token: str
    weight: float


@dataclass
class Detect:
    email_id: str
    score: float
    top_features: List[TopFeature] = field(default_factory=list)
    signals: List[Signal] = field(default_factory=list)

    def to_dict(self):
        return {
            "email_id": self.email_id,
            "score": self.score,
            "top_features": [{"token": f.token, "weight": f.weight} for f in self.top_features],
            "signals": [{"name": s.name, "detail": s.detail} for s in self.signals],
        }


@dataclass
class Decision:
    email_id: str
    action: str  # "allow", "quarantine", "escalate"
    confidence: float
    mode: str  # "suggest", "approve", "auto"
    rationale: str
    evidence: List[str] = field(default_factory=list)
    status: str = "pending"  # "pending", "approved", "auto", "overridden"
    ts: float = field(default_factory=time.time)

    def to_dict(self):
        return asdict(self)

    def to_jsonl(self):
        return json.dumps(self.to_dict())

    @staticmethod
    def from_dict(d: dict) -> "Decision":
        return Decision(**d)
