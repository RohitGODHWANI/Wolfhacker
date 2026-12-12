"""Detection module: hashing vectorizer + TF-IDF + logistic regression + FedAvg."""

import re
import numpy as np
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from sklearn.utils.murmurhash import murmurhash3_bytes_s32
from data_contract import Email, Detect, TopFeature, Signal

MODEL_DIR = Path(__file__).parent / "data" / "models"
N_FEATURES = 2**16


def _token_to_index(token: str) -> int:
    """Hash a token to a feature index, matching HashingVectorizer's internal logic."""
    h = murmurhash3_bytes_s32(token.encode("utf-8"), seed=0)
    return abs(h) % N_FEATURES


VECTORIZER = HashingVectorizer(
    n_features=N_FEATURES,
    alternate_sign=False,
    ngram_range=(1, 3),
    analyzer="word",
    strip_accents="unicode",
    lowercase=True,
)


def _extract_text(email: Email) -> str:
    """Build a rich feature string from email content."""
    parts = [email.subject, email.subject, email.body]  # subject weighted 2x
    # NOTE: the sender address is deliberately NOT used. Sender addresses in this
    # dataset are synthetic and were generated from the label, so they would leak
    # the answer. The model only sees the real email content.

    for url in email.urls:
        m = re.match(r'https?://([^/\s]+)', url)
        if m:
            parts.append(f"URL_DOMAIN_{m.group(1)}")

    body_lower = email.body.lower()
    urgency = ["urgent", "immediately", "verify your", "confirm your identity",
               "action required", "suspend", "expire", "click here", "within 24",
               "right away", "account will be"]
    found = [w for w in urgency if w in body_lower]
    if found:
        parts.append("HAS_URGENCY " * len(found))

    if re.search(r'https?://', email.body):
        parts.append("CONTAINS_URL")
    if re.search(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', email.body):
        parts.append("CONTAINS_CARD_NUMBER")

    return " ".join(parts)


def _extract_signals(email: Email) -> list[Signal]:
    signals = []
    sender_domain = email.sender.split("@")[-1] if "@" in email.sender else ""
    display_lower = email.display_name.lower()

    # Display name vs sender domain mismatch
    known_legit = {
        "bank": ["secure-bank.com", "payments.bank-corp.com"],
        "health": ["nhs-portal.org.uk", "healthmail.nhs.uk"],
        "university": ["mail.university.ac.uk", "ict.university.ac.uk"],
    }
    all_legit = [d for domains in known_legit.values() for d in domains]
    # (No sender-domain signal: sender addresses are synthetic in this dataset.)

    # URL mismatch: link text vs actual URL
    url_pattern = re.compile(r'https?://([^/\s]+)')
    for url in email.urls:
        match = url_pattern.match(url)
        if match:
            url_domain = match.group(1)
            if url_domain not in all_legit:
                signals.append(Signal(
                    name="suspicious_url",
                    detail=f"URL points to {url_domain}",
                ))

    # Urgency wording
    urgency_words = ["urgent", "immediately", "within 24 hours", "action required",
                     "right away", "as soon as possible", "expire", "suspend",
                     "verify your", "confirm your identity"]
    body_lower = email.body.lower()
    found = [w for w in urgency_words if w in body_lower]
    if found:
        signals.append(Signal(
            name="urgency_language",
            detail=f"Urgency words: {', '.join(found[:3])}",
        ))

    return signals


class LocalDetector:
    """One per organisation — trains on local data only."""

    def __init__(self, org: str):
        self.org = org
        self.model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            class_weight="balanced",
            random_state=42,
            max_iter=200,
            tol=1e-4,
        )
        self._fitted = False

    def fit(self, emails: list[Email]):
        texts = [_extract_text(e) for e in emails]
        X = VECTORIZER.transform(texts)
        X = normalize(X, norm="l2")
        y = np.array([1 if e.label == "phish" else 0 for e in emails])
        self.model.fit(X, y)
        self._fitted = True
        return self

    def get_weights(self) -> tuple[np.ndarray, np.ndarray]:
        return self.model.coef_.copy(), self.model.intercept_.copy()

    def set_weights(self, coef: np.ndarray, intercept: np.ndarray):
        self.model.coef_ = coef.copy()
        self.model.intercept_ = intercept.copy()

    def predict_proba(self, emails: list[Email]) -> np.ndarray:
        texts = [_extract_text(e) for e in emails]
        X = normalize(VECTORIZER.transform(texts), norm="l2")
        return self.model.predict_proba(X)

    def accuracy(self, emails: list[Email]) -> float:
        texts = [_extract_text(e) for e in emails]
        X = normalize(VECTORIZER.transform(texts), norm="l2")
        y = np.array([1 if e.label == "phish" else 0 for e in emails])
        return self.model.score(X, y)

    def save(self, path: Path | str | None = None):
        p = Path(path) if path else MODEL_DIR / f"{self.org}_model.joblib"
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"coef": self.model.coef_, "intercept": self.model.intercept_}, p)

    @classmethod
    def load(cls, org: str, path: Path | str | None = None) -> "LocalDetector":
        p = Path(path) if path else MODEL_DIR / f"{org}_model.joblib"
        d = cls(org)
        data = joblib.load(p)
        d.model.coef_ = data["coef"]
        d.model.intercept_ = data["intercept"]
        d.model.classes_ = np.array([0, 1])
        d._fitted = True
        return d

    def partial_refit(self, emails: list[Email]):
        texts = [_extract_text(e) for e in emails]
        X = normalize(VECTORIZER.transform(texts), norm="l2")
        y = np.array([1 if e.label == "phish" else 0 for e in emails])
        self.model.partial_fit(X, y, classes=[0, 1])

    def detect(self, email: Email) -> Detect:
        texts = [_extract_text(email)]
        X = normalize(VECTORIZER.transform(texts), norm="l2")
        proba = self.model.predict_proba(X)[0]
        score = float(proba[1]) if len(proba) > 1 else float(proba[0])

        # Top features from model coefficients
        feature_contributions = X.toarray()[0] * self.model.coef_[0]
        top_indices = np.argsort(np.abs(feature_contributions))[-5:][::-1]

        words = _extract_text(email).lower().split()
        token_map = {}
        for w in words:
            h = _token_to_index(w)
            if h not in token_map or len(w) > len(token_map[h]):
                token_map[h] = w
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            h = _token_to_index(bigram)
            if h not in token_map:
                token_map[h] = bigram

        top_features = []
        for idx in top_indices:
            if abs(feature_contributions[idx]) > 0.0005:
                token = token_map.get(idx, None)
                if token is None:
                    continue
                top_features.append(TopFeature(token=token, weight=round(float(feature_contributions[idx]), 4)))

        signals = _extract_signals(email)

        return Detect(
            email_id=email.id,
            score=round(score, 4),
            top_features=top_features,
            signals=signals,
        )


def get_feature_importance(detector: LocalDetector, email: Email, top_n: int = 8) -> list[dict]:
    """Extract top contributing words with their weights for explainability."""
    text = _extract_text(email)
    X = normalize(VECTORIZER.transform([text]), norm="l2")
    contributions = X.toarray()[0] * detector.model.coef_[0]

    words = text.lower().split()
    token_map = {}
    for w in words:
        h = _token_to_index(w)
        if h not in token_map or len(w) > len(token_map[h]):
            token_map[h] = w
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i+1]}"
        h = _token_to_index(bigram)
        if h not in token_map:
            token_map[h] = bigram

    top_indices = np.argsort(np.abs(contributions))[-top_n * 3:][::-1]
    results = []
    seen_tokens = set()
    for idx in top_indices:
        if abs(contributions[idx]) < 0.0001:
            continue
        token = token_map.get(idx, None)
        if token is None or token in seen_tokens:
            continue
        seen_tokens.add(token)
        results.append({
            "token": token,
            "weight": round(float(contributions[idx]), 4),
            "direction": "phish" if contributions[idx] > 0 else "safe",
        })
        if len(results) >= top_n:
            break
    return results


def fed_avg(detectors: list[LocalDetector], sample_counts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Federated averaging: weight by sample count."""
    total = sum(sample_counts)
    weights = [c / total for c in sample_counts]

    avg_coef = sum(w * d.get_weights()[0] for w, d in zip(weights, detectors))
    avg_intercept = sum(w * d.get_weights()[1] for w, d in zip(weights, detectors))

    return avg_coef, avg_intercept


# ── Multi-round federated averaging ─────────────────────────────────────────
LOCAL_EPOCHS = 2        # local passes over each org's data per round
LEARNING_RATE = 0.5
NOISE_SIGMA = 0.01      # Gaussian noise added to every shared update (not formal DP)


def _features(emails: list[Email]):
    return normalize(VECTORIZER.transform([_extract_text(e) for e in emails]), norm="l2")


def _labels(emails: list[Email]) -> np.ndarray:
    return np.array([1 if e.label == "phish" else 0 for e in emails])


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    w = np.ones(len(y))
    for c in (0, 1):
        m = y == c
        if m.sum():
            w[m] = len(y) / (2 * m.sum())
    return w


def detector_from_weights(org: str, coef: np.ndarray, intercept: float) -> "LocalDetector":
    d = LocalDetector(org)
    d.model.coef_ = np.asarray(coef, dtype=float).reshape(1, -1).copy()
    d.model.intercept_ = np.array([float(intercept)])
    d.model.classes_ = np.array([0, 1])
    d._fitted = True
    return d


def train_federated(datasets: dict[str, list[Email]], rounds: int = 10, epochs: int = LOCAL_EPOCHS,
                    sigma: float = NOISE_SIGMA, seed: int = 42, eval_emails: list[Email] | None = None,
                    init: tuple[np.ndarray, float] | None = None, history: list | None = None):
    """FedAvg: each round every org starts from the shared model, trains locally,
    and sends back only its weight update (plus Gaussian noise). The server
    averages the updates, weighted by each org's number of emails.
    Raw emails never leave an org. Returns (coef, intercept, accuracy_per_round)."""
    rng = np.random.default_rng(seed)
    data = {k: (_features(v), _labels(v)) for k, v in datasets.items() if v}
    if eval_emails:
        Xe, ye = _features(eval_emails), _labels(eval_emails)
    g_coef = np.zeros(N_FEATURES) if init is None else np.asarray(init[0], dtype=float).ravel().copy()
    g_int = 0.0 if init is None else float(init[1])
    sizes = np.array([X.shape[0] for X, _ in data.values()], dtype=float)
    weights = sizes / sizes.sum()
    accs = []
    for r in range(rounds):
        updates = []
        for X, y in data.values():
            clf = SGDClassifier(loss="log_loss", alpha=1e-5, learning_rate="constant",
                                eta0=LEARNING_RATE, random_state=seed + r)
            clf.partial_fit(X[:1], y[:1], classes=[0, 1])      # initialise shapes
            clf.coef_ = g_coef[None, :].copy()
            clf.intercept_ = np.array([g_int])
            for _ in range(epochs):
                clf.partial_fit(X, y, sample_weight=_balanced_weights(y))
            d_coef = clf.coef_[0] - g_coef
            d_int = clf.intercept_[0] - g_int
            if sigma > 0:
                d_coef = d_coef + rng.normal(0.0, sigma, d_coef.shape)
                d_int = d_int + rng.normal(0.0, sigma)
            updates.append((d_coef, d_int))
        g_coef = g_coef + sum(w * u[0] for w, u in zip(weights, updates))
        g_int = g_int + sum(w * u[1] for w, u in zip(weights, updates))
        if eval_emails:
            accs.append(float((((Xe @ g_coef) + g_int > 0).astype(int) == ye).mean()))
        if history is not None:
            history.append((g_coef.copy(), g_int))
    return g_coef, g_int, accs


HOLDOUT_FRACTION = 0.3
HOLDOUT_SEED = 42


def split_holdout(org_emails: dict[str, list[Email]]) -> tuple[dict[str, list[Email]], dict[str, list[Email]]]:
    """Fixed, seeded 70/30 train/test split per organisation (stratified by label)."""
    rng = np.random.default_rng(HOLDOUT_SEED)
    train, test = {}, {}
    for org, emails in org_emails.items():
        # Red-team and trap emails are kept out of both training and evaluation.
        emails = [e for e in emails if e.id.startswith("e-")]
        tr, te = [], []
        for label in ("phish", "ham"):
            group = sorted((e for e in emails if e.label == label), key=lambda e: e.id)
            idx = rng.permutation(len(group))
            n_test = int(round(len(group) * HOLDOUT_FRACTION))
            te += [group[i] for i in idx[:n_test]]
            tr += [group[i] for i in idx[n_test:]]
        train[org], test[org] = tr, te
    return train, test


def run_federation(org_emails: dict[str, list[Email]], n_rounds: int = 8, force_retrain: bool = False) -> dict:
    """Run federated learning across organisations.

    Models are trained on a fixed 70% split of each org's emails and every
    reported accuracy is measured on the held-out 30% the models never saw.
    """
    orgs = list(org_emails.keys())
    train_emails, test_emails = split_holdout(org_emails)
    org_emails = train_emails
    all_emails = [e for emails in test_emails.values() for e in emails]
    history_path = MODEL_DIR / "federation_history_fedavg_v1.joblib"

    # Try loading cached model
    if not force_retrain and history_path.exists():
        try:
            cached = joblib.load(history_path)
            fed = LocalDetector.load(orgs[0])
            cached["federated_detector"] = fed
            # Also load local detectors
            local_detectors = {}
            for org in orgs:
                local_path = MODEL_DIR / f"{org}_local_model.joblib"
                if local_path.exists():
                    local_detectors[org] = LocalDetector.load(org, local_path)
            cached["local_detectors"] = local_detectors
            return cached
        except Exception:
            pass

    rounds_hist = []
    fed_coef, fed_int, per_round = train_federated(
        org_emails, rounds=n_rounds, eval_emails=all_emails, history=rounds_hist)
    fed = detector_from_weights(orgs[0], fed_coef, fed_int)

    history = {
        "rounds": list(range(1, n_rounds + 1)),
        "global_accuracy": per_round,
        "noise_sigma": NOISE_SIGMA,
        "local_epochs": LOCAL_EPOCHS,
    }

    # Local-only baselines: same training procedure, but each org uses only its own data
    local_baselines = {}
    local_detectors = {}
    for org in orgs:
        c, i, _ = train_federated({org: org_emails[org]}, rounds=n_rounds, sigma=0.0)
        local_model = detector_from_weights(org, c, i)
        local_baselines[org] = local_model.accuracy(all_emails)
        local_model.save(MODEL_DIR / f"{org}_local_model.joblib")
        local_detectors[org] = local_model

    # Pooled ceiling: same procedure on everyone's data in one place (what federation avoids)
    c, i, _ = train_federated({"pooled": [e for v in org_emails.values() for e in v]}, rounds=n_rounds, sigma=0.0)
    history["pooled_accuracy"] = detector_from_weights("pooled", c, i).accuracy(all_emails)

    history["local_baselines"] = local_baselines
    history["test_ids"] = [e.id for e in all_emails]
    history["n_train"] = sum(len(v) for v in org_emails.values())
    history["federated_detector"] = fed
    history["local_detectors"] = local_detectors

    # Save federated model and history
    fed.save()
    cache_save = {k: v for k, v in history.items() if k not in ("federated_detector", "local_detectors")}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache_save, history_path)

    return history


# ── New-campaign scenario (designed demo) ───────────────────────────────────
CAMPAIGN_THEME = "stock"      # stock-pump scam emails from the real dataset
CAMPAIGN_HOST = "health"      # the org that receives and labels the campaign
CAMPAIGN_SEEN = 120           # campaign emails the host org labels
CAMPAIGN_HELD = 180           # campaign emails nobody trains on (evaluation)


def run_campaign_scenario(org_emails: dict[str, list[Email]], fed: "LocalDetector",
                          local_detectors: dict[str, "LocalDetector"]) -> dict:
    """One org sees a new campaign; after ONE sharing round, do the others catch it?

    Campaign emails are real phishing emails from the public dataset that are not
    among the 600 used elsewhere. The host org labels CAMPAIGN_SEEN of them and
    trains on them locally; only its noisy weight update is shared. Detection is
    measured on CAMPAIGN_HELD different campaign emails that no model trains on.
    """
    import random
    from generate_emails import _load_csv

    used = {e.body for v in org_emails.values() for e in v}
    rows = [(t, l) for t, l in _load_csv() if t not in used]
    camp = sorted(t for t, l in rows if l == "phish" and CAMPAIGN_THEME in t.lower())
    random.Random(7).shuffle(camp)
    legit_theme = sorted(t for t, l in rows if l == "ham" and CAMPAIGN_THEME in t.lower())[:300]

    def mk(texts, label, prefix):
        return [Email(id=f"{prefix}-{i:04d}", org=CAMPAIGN_HOST, sender="", display_name="",
                      subject=t.split("\n")[0][:80], body=t, label=label) for i, t in enumerate(texts)]

    seen = mk(camp[:CAMPAIGN_SEEN], "phish", "camp-seen")
    held = mk(camp[CAMPAIGN_SEEN:CAMPAIGN_SEEN + CAMPAIGN_HELD], "phish", "camp-held")
    legit = mk(legit_theme, "ham", "camp-legit")

    train, test = split_holdout(org_emails)
    test_all = [e for v in test.values() for e in v]
    datasets = dict(train)
    datasets[CAMPAIGN_HOST] = train[CAMPAIGN_HOST] + seen
    c, i, _ = train_federated(datasets, rounds=1, init=(fed.model.coef_[0], fed.model.intercept_[0]))
    after = detector_from_weights("after", c, i)

    def caught(det, es):
        return float((det.model.predict(_features(es)) == 1).mean())

    return {
        "theme": CAMPAIGN_THEME, "host": CAMPAIGN_HOST,
        "n_seen": len(seen), "n_held": len(held), "n_legit": len(legit),
        "local_caught": {o: caught(d, held) for o, d in local_detectors.items()},
        "shared_before": caught(fed, held),
        "shared_after": caught(after, held),
        "acc_before": fed.accuracy(test_all), "acc_after": after.accuracy(test_all),
        "fp_before": 1 - fed.accuracy(legit), "fp_after": 1 - after.accuracy(legit),
        "example_subject": held[0].subject if held else "",
    }
