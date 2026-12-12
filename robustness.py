"""Adversarial robustness: disguise phishing text the way attackers do, and a
normalisation defence that undoes common disguises.

Inspired by Kulal et al., "Robust ML-based Detection of Conventional,
LLM-Generated, and Adversarial Phishing Emails Using Advanced Text
Preprocessing" (arXiv:2510.11915), which tests character-level attacks
(DeepWordBug, Pruthi, TextBugger, homoglyph edits) and defends with text
preprocessing. This is our own simplified implementation, not a reproduction.
"""

from __future__ import annotations

import random
import re
import unicodedata

# Latin -> visually identical Cyrillic/Greek letters
HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "i": "і", "c": "с", "p": "р", "x": "х", "y": "у", "s": "ѕ", "j": "ј"}
REVERSE_HOMOGLYPHS = {v: k for k, v in HOMOGLYPHS.items()}
REVERSE_HOMOGLYPHS.update({"А": "a", "Е": "e", "О": "o", "Р": "p", "С": "c", "Х": "x", "Ι": "i", "Ο": "o", "Α": "a", "Ε": "e"})
LEET = {"a": "4", "e": "3", "o": "0", "i": "1", "s": "5", "t": "7"}
REVERSE_LEET = {"4": "a", "3": "e", "0": "o", "1": "i", "5": "s", "7": "t", "@": "a", "$": "s"}
ZERO_WIDTH = "​‌‍⁠﻿­"

ATTACKS = {
    "homoglyph": "Lookalike letters (Cyrillic 'а' for Latin 'a')",
    "leetspeak": "Leetspeak (p4ssw0rd, v3rify)",
    "zero_width": "Hidden zero-width characters inside words",
    "separators": "Letters split with dots (v.e.r.i.f.y)",
    "typos": "Swapped and dropped letters (typos)",
}


def _perturb_word(word: str, attack: str, rng: random.Random) -> str:
    if attack == "homoglyph":
        return "".join(HOMOGLYPHS.get(ch, ch) if rng.random() < 0.6 else ch for ch in word)
    if attack == "leetspeak":
        return "".join(LEET.get(ch.lower(), ch) if rng.random() < 0.6 else ch for ch in word)
    if attack == "zero_width":
        pos = rng.randint(1, len(word) - 1)
        return word[:pos] + rng.choice(ZERO_WIDTH[:4]) + word[pos:]
    if attack == "separators":
        return ".".join(word)
    if attack == "typos":
        i = rng.randint(0, len(word) - 2)
        if rng.random() < 0.5:
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        return word[:i] + word[i + 1:]
    return word


def perturb(text: str, attack: str, rate: float = 0.5, seed: int = 0) -> str:
    """Disguise a share (`rate`) of the words with 4+ letters using one attack."""
    rng = random.Random(seed)

    def repl(m: re.Match) -> str:
        w = m.group(0)
        return _perturb_word(w, attack, rng) if rng.random() < rate else w

    return re.sub(r"[A-Za-z]{4,}", repl, text)


def normalise(text: str) -> str:
    """Undo common disguises before the model reads the text."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch not in ZERO_WIDTH)
    text = "".join(REVERSE_HOMOGLYPHS.get(ch, ch) for ch in text)
    # Letters split by single separators: v.e.r.i.f.y -> verify
    text = re.sub(r"\b(?:[A-Za-z][.\-_*]){2,}[A-Za-z]\b", lambda m: re.sub(r"[.\-_*]", "", m.group(0)), text)

    # Leetspeak inside tokens that mix letters and digit/symbol substitutes
    def deleet(m: re.Match) -> str:
        tok = m.group(0)
        if re.search(r"[A-Za-z]", tok) and re.search(r"[0-9@$]", tok) and not re.fullmatch(r"[A-Za-z]*\d+", tok):
            return "".join(REVERSE_LEET.get(ch, ch) for ch in tok)
        return tok

    return re.sub(r"[A-Za-z0-9@$]+", deleet, text)


def run_robustness_test(org_emails, rounds: int = 15, rate: float = 0.5) -> dict:
    """Train the federated model with and without normalisation (same split, same
    procedure) and measure how much disguised held-out phishing each still catches."""
    import copy
    import detector

    train, test = detector.split_holdout(org_emails)
    test_all = [e for v in test.values() for e in v]
    phish = [e for e in test_all if e.label == "phish"]
    original = detector._extract_text

    def normalised_extract(e):
        e2 = copy.copy(e)
        e2.subject, e2.body = normalise(e.subject), normalise(e.body)
        return original(e2)

    def caught(d, emails):
        return float((d.model.predict(detector._features(emails)) == 1).mean())

    results = {}
    try:
        for name, extract in (("baseline", original), ("normalised", normalised_extract)):
            detector._extract_text = extract
            c, i, _ = detector.train_federated(train, rounds=rounds)
            d = detector.detector_from_weights(name, c, i)
            r = {"clean_accuracy": d.accuracy(test_all), "clean": caught(d, phish)}
            for attack in ATTACKS:
                disguised = []
                for k, e in enumerate(phish):
                    e2 = copy.copy(e)
                    e2.subject = perturb(e.subject, attack, rate, seed=k + 1)
                    e2.body = perturb(e.body, attack, rate, seed=k)
                    disguised.append(e2)
                r[attack] = caught(d, disguised)
            results[name] = r
    finally:
        detector._extract_text = original
    example = perturb("Please verify your account password immediately", "homoglyph", 1.0, seed=3)
    return {"results": results, "n_phish": len(phish), "rate": rate, "example": example}
