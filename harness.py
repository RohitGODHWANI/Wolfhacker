"""Replay harness: run the agent in each mode on labelled incidents, score, and produce assurance data."""

import json
from data_contract import Email, Decision
from detector import LocalDetector
from agent import make_decision, LOW_THRESHOLD, HIGH_THRESHOLD, AUTO_THRESHOLD


MISSED_PHISH_COST = 10.0
FALSE_QUARANTINE_COST = 1.0
CORRECT_COST = 0.0


def replay_incidents(
    emails: list[Email],
    detector: LocalDetector,
    mode: str,
) -> list[dict]:
    """Replay labelled incidents under a given autonomy mode. Returns scored results."""
    results = []

    for email in emails:
        detect = detector.detect(email)
        decision = make_decision(detect, mode=mode)

        # Score against ground truth
        is_phish = email.label == "phish"
        acted_phish = decision.action in ("quarantine", "escalate")

        if is_phish and not acted_phish:
            outcome = "missed_phish"
            cost = MISSED_PHISH_COST
        elif not is_phish and acted_phish:
            outcome = "false_quarantine"
            cost = FALSE_QUARANTINE_COST
        else:
            outcome = "correct"
            cost = CORRECT_COST

        needs_human = decision.status == "pending"

        results.append({
            "email_id": email.id,
            "org": email.org,
            "true_label": email.label,
            "score": detect.score,
            "action": decision.action,
            "status": decision.status,
            "mode": mode,
            "outcome": outcome,
            "cost": cost,
            "needs_human": needs_human,
        })

    return results


def compute_metrics(results: list[dict]) -> dict:
    """Compute precision, recall, false-quarantine rate, human share, total cost."""
    n = len(results)
    if n == 0:
        return {}

    true_phish = sum(1 for r in results if r["true_label"] == "phish")
    true_ham = n - true_phish
    detected_phish = sum(1 for r in results if r["action"] in ("quarantine", "escalate"))

    tp = sum(1 for r in results if r["true_label"] == "phish" and r["action"] in ("quarantine", "escalate"))
    fp = sum(1 for r in results if r["true_label"] == "ham" and r["action"] in ("quarantine", "escalate"))
    fn = sum(1 for r in results if r["true_label"] == "phish" and r["action"] == "allow")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fq_rate = fp / true_ham if true_ham > 0 else 0.0
    human_share = sum(1 for r in results if r["needs_human"]) / n
    total_cost = sum(r["cost"] for r in results)
    avg_cost = total_cost / n

    return {
        "total": n,
        "true_phish": true_phish,
        "true_ham": true_ham,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_quarantine_rate": round(fq_rate, 4),
        "human_share": round(human_share, 4),
        "total_cost": round(total_cost, 2),
        "avg_cost": round(avg_cost, 4),
    }


def run_assurance(
    emails: list[Email],
    detector: LocalDetector,
) -> dict:
    """Run the full assurance evaluation across all three modes."""
    modes = ["suggest", "approve", "auto"]
    assurance = {}

    for mode in modes:
        results = replay_incidents(emails, detector, mode)
        metrics = compute_metrics(results)
        assurance[mode] = {
            "results": results,
            "metrics": metrics,
        }

    return assurance


def recommend_setting(assurance: dict) -> dict:
    """Recommend the best autonomy setting based on the assurance data."""
    best_mode = None
    best_score = float("inf")

    for mode, data in assurance.items():
        m = data["metrics"]
        # Balance: low error cost + moderate human workload
        # Missed phish is 10x worse than false quarantine
        score = m["avg_cost"] + 0.5 * m["human_share"]
        if score < best_score:
            best_score = score
            best_mode = mode

    auto_metrics = assurance["auto"]["metrics"]
    recommend = {
        "mode": best_mode,
        "reason": "",
    }

    if auto_metrics["recall"] >= 0.95 and auto_metrics["false_quarantine_rate"] <= 0.10:
        recommend["mode"] = "auto"
        recommend["reason"] = (
            f"Auto mode flags {auto_metrics['recall']:.0%} of phishing (quarantined or sent to a human) and wrongly flags "
            f"{auto_metrics['false_quarantine_rate']:.0%} of legitimate emails. "
            f"Recommend: auto-quarantine above {AUTO_THRESHOLD} confidence, humans for everything else."
        )
    else:
        recommend["mode"] = "approve"
        recommend["reason"] = (
            f"With the flag threshold at {LOW_THRESHOLD}, {auto_metrics['recall']:.1%} of phishing is flagged for quarantine or human review "
            f"({auto_metrics['fn']} let through), and {auto_metrics['false_quarantine_rate']:.1%} of legitimate emails are wrongly flagged. "
            f"That is below the 95% bar for full autonomy. "
            f"Recommend: auto-quarantine above {AUTO_THRESHOLD} confidence, a human approves everything uncertain."
        )

    return recommend
