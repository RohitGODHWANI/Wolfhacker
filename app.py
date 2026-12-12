"""ShieldLoop — Interactive Gmail-style phishing triage demo."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import datetime
import re
import html
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from generate_emails import generate_dataset, RED_TEAM_EMAILS
from detector import run_federation, get_feature_importance, run_campaign_scenario
from robustness import run_robustness_test, ATTACKS
from agent import make_decision, LOW_THRESHOLD, HIGH_THRESHOLD, AUTO_THRESHOLD
from harness import run_assurance, recommend_setting


st.set_page_config(
    page_title="ShieldLoop",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --accent: #6366f1;
    --accent-light: #818cf8;
    --accent-glow: rgba(99,102,241,0.25);
    --success: #10b981;
    --danger: #ef4444;
    --warning: #f59e0b;
    --bg-card: rgba(30,32,44,0.65);
    --bg-card-hover: rgba(40,43,58,0.8);
    --border: rgba(255,255,255,0.08);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
}
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding: 1rem 2rem 2rem !important; max-width: 1500px; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1021 0%, #161830 100%) !important;
    border-right: 1px solid var(--border);
}

button[data-baseweb="tab"] {
    font-weight: 600 !important; font-size: 0.95rem !important;
    padding: 0.75rem 1.5rem !important; border-radius: 10px 10px 0 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] { background: var(--accent) !important; color: white !important; }
div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }

div[data-testid="stMetric"] {
    background: var(--bg-card) !important; backdrop-filter: blur(12px);
    border: 1px solid var(--border) !important; border-radius: 16px !important;
    padding: 1.25rem 1.5rem !important;
}
div[data-testid="stMetric"] label { font-size: 0.82rem !important; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-secondary) !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 700 !important; }

details[data-testid="stExpander"] {
    background: var(--bg-card) !important; backdrop-filter: blur(12px);
    border: 1px solid var(--border) !important; border-radius: 14px !important;
    margin-bottom: 0.75rem !important;
}
details[data-testid="stExpander"]:hover { border-color: var(--accent-light) !important; box-shadow: 0 0 20px var(--accent-glow); }

.sl-card {
    background: var(--bg-card); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 16px;
    padding: 1.5rem; margin-bottom: 1rem;
}
.sl-card:hover { border-color: var(--accent-light); box-shadow: 0 0 24px var(--accent-glow); transform: translateY(-2px); }
.sl-card h3 { margin: 0 0 0.5rem 0; font-weight: 700; }
.sl-card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-secondary); margin-bottom: 0.25rem; }
.sl-card .value { font-size: 2rem; font-weight: 800; line-height: 1.1; }

.hero { text-align: center; padding: 0.5rem 0 1.5rem; }
.hero h1 { font-size: 2rem; font-weight: 800; background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.25rem; }
.hero .subtitle { color: var(--text-secondary); font-size: 1rem; }

/* Gmail email row */
.email-row {
    display: flex; align-items: center; gap: 0.75rem;
    padding: 0.75rem 1rem; border-radius: 12px;
    border: 1px solid var(--border); margin-bottom: 0.5rem;
    cursor: pointer; transition: all 0.2s ease;
    background: var(--bg-card);
}
.email-row:hover { border-color: var(--accent-light); background: var(--bg-card-hover); transform: translateX(4px); }
.email-row.unread { border-left: 3px solid var(--accent); }
.email-row.phish-detected { border-left: 3px solid #ef4444; }
.email-row.safe { border-left: 3px solid #10b981; }
.email-avatar { width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.9rem; color: white; flex-shrink: 0; }
.email-content { flex: 1; min-width: 0; }
.email-sender { font-weight: 600; font-size: 0.88rem; color: var(--text-primary); }
.email-subject { font-size: 0.85rem; color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.email-preview { font-size: 0.78rem; color: #64748b; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }
.email-meta { text-align: right; flex-shrink: 0; }
.email-time { font-size: 0.75rem; color: #64748b; }
.email-badge { font-size: 0.7rem; font-weight: 700; padding: 0.15rem 0.5rem; border-radius: 100px; margin-top: 0.25rem; display: inline-block; }

/* Folder tabs */
.folder-tab { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.4rem 0.8rem; border-radius: 8px; font-size: 0.82rem; font-weight: 600; cursor: pointer; transition: all 0.2s; margin-right: 0.25rem; }
.folder-tab.active { background: var(--accent); color: white; }
.folder-tab:not(.active) { background: rgba(255,255,255,0.03); color: var(--text-secondary); }

/* Feature bar */
.feat-bar { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.4rem; font-size: 0.82rem; }
.feat-bar .word { font-weight: 600; min-width: 100px; }
.feat-bar .bar { height: 8px; border-radius: 4px; transition: width 0.5s ease; }
.feat-bar .weight { font-size: 0.75rem; color: #94a3b8; }

/* Org comparison cards */
.org-compare { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.75rem; }

/* Score ring inline */
.score-ring-sm { display: inline-flex; align-items: center; gap: 0.3rem; }

.js-plotly-plot .plotly .main-svg { border-radius: 14px; }

/* Responsive */
@media (max-width: 768px) {
    .org-compare { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94a3b8"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    margin=dict(l=50, r=50, t=30, b=50),
    hoverlabel=dict(bgcolor="#1e2030", font_size=13, font_family="Inter"),
)

ORG_META = {
    "bank": {"emoji": "🏦", "label": "Bank", "color": "#6366f1", "themes": "Invoice & payment scams"},
    "health": {"emoji": "🏥", "label": "Health", "color": "#10b981", "themes": "Credential & portal scams"},
    "university": {"emoji": "🎓", "label": "University", "color": "#f59e0b", "themes": "Fake IT & prize scams"},
}

AVATAR_COLORS = ["#6366f1", "#ef4444", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6", "#06b6d4", "#f97316"]

ACTION_COLORS = {"quarantine": "#ef4444", "escalate": "#f59e0b", "allow": "#10b981"}
ACTION_ICONS = {"quarantine": "🚫", "escalate": "⚠️", "allow": "✅"}


MODEL_VERSION = "v6_fedavg"
CC4_URL = "https://www.ncsc.gov.uk/collection/problem-book/cross-cutting/cc4-make-phishing-thing-past"

@st.cache_resource
def load_and_train(_version=MODEL_VERSION):
    emails = generate_dataset(n_per_org=200)
    org_emails = {}
    for e in emails:
        org_emails.setdefault(e.org, []).append(e)
    history = run_federation(org_emails, n_rounds=15)
    return emails, org_emails, history


def init_session_state():
    if "inbox_emails" not in st.session_state:
        st.session_state.inbox_emails = []
    if "selected_email_id" not in st.session_state:
        st.session_state.selected_email_id = None
    if "current_detection" not in st.session_state:
        st.session_state.current_detection = None
    if "current_decision" not in st.session_state:
        st.session_state.current_decision = None
    if "analyst_actions" not in st.session_state:
        st.session_state.analyst_actions = {}
    if "email_pool_index" not in st.session_state:
        st.session_state.email_pool_index = 0
    if "decisions" not in st.session_state:
        st.session_state.decisions = {}


def render_email_row(email, detect=None, decision=None, idx=0):
    initial = email.display_name[0].upper() if email.display_name else "?"
    color = AVATAR_COLORS[hash(email.display_name) % len(AVATAR_COLORS)]

    if decision:
        if decision.action == "quarantine":
            row_cls = "phish-detected"
            badge_html = '<span class="email-badge" style="background:rgba(239,68,68,0.15);color:#f87171;">QUARANTINE</span>'
        elif decision.action == "escalate":
            row_cls = "unread"
            badge_html = '<span class="email-badge" style="background:rgba(245,158,11,0.15);color:#fbbf24;">ESCALATE</span>'
        else:
            row_cls = "safe"
            badge_html = '<span class="email-badge" style="background:rgba(16,185,129,0.15);color:#34d399;">SAFE</span>'
    else:
        row_cls = "unread"
        badge_html = '<span class="email-badge" style="background:rgba(99,102,241,0.15);color:#a5b4fc;">NEW</span>'

    score_html = ""
    if detect:
        sc = detect.score
        sc_color = "#ef4444" if sc >= HIGH_THRESHOLD else "#f59e0b" if sc >= LOW_THRESHOLD else "#10b981"
        score_html = f'<div style="font-size:0.75rem;font-weight:700;color:{sc_color};margin-top:2px;">{sc:.0%}</div>'

    preview = email.body[:80].replace("\n", " ").replace("<", "&lt;").replace(">", "&gt;")
    org_emoji = ORG_META.get(email.org, {}).get("emoji", "")
    subject_safe = email.subject.replace("<", "&lt;").replace(">", "&gt;")
    name_safe = email.display_name.replace("<", "&lt;").replace(">", "&gt;")

    html = (
        f'<div class="email-row {row_cls}">'
        f'<div class="email-avatar" style="background:{color};">{initial}</div>'
        f'<div class="email-content">'
        f'<div class="email-sender">{name_safe} <span style="color:#64748b;font-weight:400;font-size:0.78rem;">&lt;{email.sender}&gt;</span></div>'
        f'<div class="email-subject">{org_emoji} {subject_safe}</div>'
        f'<div class="email-preview">{preview}</div>'
        f'</div>'
        f'<div class="email-meta">{badge_html}{score_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_feature_bars(features):
    if not features:
        return
    max_weight = max(abs(f["weight"]) for f in features) if features else 1
    for f in features:
        pct = min(abs(f["weight"]) / max_weight * 100, 100)
        color = "#ef4444" if f["direction"] == "phish" else "#10b981"
        sign = "+" if f["direction"] == "phish" else "-"
        st.markdown(f"""
        <div class="feat-bar">
            <span class="word" style="color:{color};">{f['token']}</span>
            <div style="flex:1;background:rgba(255,255,255,0.05);border-radius:4px;overflow:hidden;">
                <div class="bar" style="width:{pct}%;background:{color};"></div>
            </div>
            <span class="weight">{sign}{abs(f['weight']):.3f}</span>
        </div>
        """, unsafe_allow_html=True)


def plain_reasons(features, signals, max_reasons=3):
    """Turn the model's real top phishing-direction features into plain language."""
    reasons, words = [], []
    special = {
        "has_urgency": "It uses pressure or urgency language",
        "contains_url": "It asks you to follow a link",
        "contains_card_number": "It contains what looks like a card number",
    }
    for f in features:
        if f["direction"] != "phish":
            continue
        tok = f["token"].lower()
        if tok in special:
            if special[tok] not in reasons:
                reasons.append(special[tok])
        elif tok.startswith("url_domain_"):
            reasons.append(f"It links to {html.escape(tok[len('url_domain_'):])}")
        elif tok.isascii() and len(tok) > 2 and not any(w in ENGLISH_STOP_WORDS for w in tok.split()):
            words.append(html.escape(tok))
    if words:
        reasons.append("It uses wording common in scam emails: " + ", ".join(f"&lsquo;{w}&rsquo;" for w in words[:4]))
    for sig in signals:
        if sig.name == "urgency_language" and not any("urgency" in r for r in reasons):
            reasons.append("It uses pressure or urgency language")
    return reasons[:max_reasons]


def render_user_view(score, reasons, subject):
    """Prototype of what the recipient would see, with friction scaled to risk."""
    subj = html.escape(subject or "(no subject)")
    if score < LOW_THRESHOLD:
        st.markdown(
            '<div class="sl-card" style="border-left:4px solid #10b981;font-size:0.88rem;">'
            '<strong style="color:#34d399;">Low risk: no interruption.</strong> '
            '<span style="color:#94a3b8;">The email is delivered normally. The user is not asked to judge it.</span></div>',
            unsafe_allow_html=True)
        return
    items = "".join(f"<li>{r}</li>" for r in reasons) or "<li>The detector's overall score for this email is high.</li>"
    if score < HIGH_THRESHOLD:
        st.markdown(
            f'<div style="border:1px solid rgba(245,158,11,0.5);background:rgba(245,158,11,0.08);border-radius:10px;padding:0.8rem 1rem;font-size:0.88rem;">'
            f'<strong style="color:#fbbf24;">⚠️ Be careful with this email</strong>'
            f'<div style="color:#cbd5e1;margin-top:0.3rem;">We couldn\'t confirm it\'s safe. Before clicking links or replying:</div>'
            f'<ul style="color:#cbd5e1;margin:0.3rem 0 0 1.1rem;padding:0;">{items}</ul>'
            f'<div style="margin-top:0.5rem;"><span style="background:#f59e0b;color:#111;padding:0.25rem 0.7rem;border-radius:6px;font-weight:600;">Report suspicious</span></div>'
            '</div>', unsafe_allow_html=True)
        return
    st.markdown(
        f'<div style="border:2px solid #ef4444;background:rgba(239,68,68,0.08);border-radius:12px;padding:1.1rem 1.2rem;text-align:center;">'
        f'<div style="font-size:2rem;">🛑</div>'
        f'<div style="font-weight:800;font-size:1.15rem;color:#f87171;">This email is very likely a scam</div>'
        f'<div style="color:#94a3b8;font-size:0.82rem;margin:0.2rem 0 0.6rem;">&ldquo;{subj}&rdquo; has been held back. Why:</div>'
        f'<ul style="text-align:left;color:#e2e8f0;font-size:0.88rem;display:inline-block;margin:0 auto 0.8rem;">{items}</ul>'
        f'<div style="display:flex;gap:0.6rem;justify-content:center;flex-wrap:wrap;">'
        f'<span style="background:#ef4444;color:white;padding:0.5rem 1.1rem;border-radius:8px;font-weight:700;">Report as phishing</span>'
        f'<span style="background:rgba(255,255,255,0.12);color:white;padding:0.5rem 1.1rem;border-radius:8px;font-weight:600;">Go back to inbox</span></div>'
        f'<div style="margin-top:0.6rem;font-size:0.72rem;color:#64748b;text-decoration:underline;">Proceed anyway (an analyst is notified)</div>'
        '</div>', unsafe_allow_html=True)


def render_score_donut(score, size=180, key="donut"):
    color = "#ef4444" if score >= HIGH_THRESHOLD else "#f59e0b" if score >= LOW_THRESHOLD else "#10b981"
    fig = go.Figure(go.Pie(
        values=[score, 1 - score], hole=0.78,
        marker=dict(colors=[color, "rgba(255,255,255,0.05)"]),
        textinfo="none", hoverinfo="none", sort=False,
    ))
    fig.add_annotation(text=f"<b>{score:.0%}</b>", showarrow=False,
                       font=dict(size=28, color="#f1f5f9", family="Inter"))
    fig.update_layout(height=size, showlegend=False,
                      margin=dict(l=5, r=5, t=5, b=5),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, key=key)


@st.cache_resource(show_spinner=False)
def get_campaign_scenario(_version, _org_emails, _fed, _locals):
    return run_campaign_scenario(_org_emails, _fed, _locals)


@st.cache_resource(show_spinner=False)
def get_robustness(_version, _org_emails):
    return run_robustness_test(_org_emails)


@st.cache_resource(show_spinner=False)
def get_autonomy_recommendation(_emails, _detector):
    """Replay all emails through each autonomy mode once and cache the recommendation."""
    assurance = run_assurance(_emails, _detector)
    recommendation = recommend_setting(assurance)
    return recommendation, assurance[recommendation["mode"]]["metrics"]


def main():
    init_session_state()

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 0.5rem;">
            <div style="font-size:2.5rem;">🛡️</div>
            <div style="font-size:1.3rem; font-weight:800; background:linear-gradient(135deg,#6366f1,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">ShieldLoop</div>
            <div style="font-size:0.8rem; color:#64748b; margin-top:0.2rem;">Federated Phishing Defence</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        st.markdown(
            '<div style="text-align:center;padding:0.3rem 0.8rem;border-radius:100px;font-weight:600;font-size:0.85rem;'
            'background:rgba(99,102,241,0.1);color:#fbbf24;">APPROVE MODE</div>', unsafe_allow_html=True)
        st.caption("Human-in-the-loop for uncertain scores")

        st.markdown("---")
        st.markdown("#### Thresholds")
        ct1, ct2, ct3 = st.columns(3)
        ct1.markdown(f'<div style="text-align:center;"><div style="font-size:0.65rem;color:#64748b;text-transform:uppercase;">Low</div><div style="font-size:1.3rem;font-weight:700;color:#10b981;">{LOW_THRESHOLD}</div></div>', unsafe_allow_html=True)
        ct2.markdown(f'<div style="text-align:center;"><div style="font-size:0.65rem;color:#64748b;text-transform:uppercase;">High</div><div style="font-size:1.3rem;font-weight:700;color:#f59e0b;">{HIGH_THRESHOLD}</div></div>', unsafe_allow_html=True)
        ct3.markdown(f'<div style="text-align:center;"><div style="font-size:0.65rem;color:#64748b;text-transform:uppercase;">Auto</div><div style="font-size:1.3rem;font-weight:700;color:#ef4444;">{AUTO_THRESHOLD}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div style="font-size:0.72rem;color:#475569;text-align:center;">SpyHack NCSC · Dec 2026<br/>Actions from scores & rules, never LLMs</div>', unsafe_allow_html=True)

    mode = "approve"

    # ── Load data ──
    with st.spinner("Loading federated model..."):
        emails, org_emails, history = load_and_train()

    fed_detector = history["federated_detector"]
    local_detectors = history.get("local_detectors", {})
    # Held-out emails (30%, fixed seed) that no model was trained on
    test_ids = set(history.get("test_ids", []))
    test_emails = [e for e in emails if e.id in test_ids]
    n_train = history.get("n_train", len(emails) - len(test_emails))
    _test_phish = [e for e in test_emails if e.label == "phish"]
    fed_recall = float(np.mean(fed_detector.predict_proba(_test_phish)[:, 1] >= 0.5)) if _test_phish else 0.0
    pooled_acc = history.get("pooled_accuracy")

    # ── Problem statement ──
    st.markdown(
        '<div class="sl-card" style="border-left:4px solid #6366f1;padding:0.9rem 1.2rem;">'
        '<div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;color:#818cf8;font-weight:700;">'
        f'NCSC Problem Book · <a href="{CC4_URL}" target="_blank" style="color:#818cf8;">CC4: How do we make phishing a thing of the past?</a></div>'
        '<div style="color:var(--text-primary);font-size:0.95rem;margin-top:0.35rem;">'
        'The NCSC argues that users should not be the last line of defence: computers, not people, should carry the burden of spotting phishing. '
        'ShieldLoop contributes to CC4\'s <strong>"keeping phishing away from users"</strong> strand: automatic detection of malicious messages, '
        'with organisations sharing what they learn without sharing private email.</div>'
        '<div style="color:#64748b;font-size:0.78rem;margin-top:0.35rem;">A research prototype on a synthetic benchmark. It reduces how much phishing reaches people; it does not eliminate it.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Tabs ──
    tab_fed, tab_inbox, tab_redteam, tab_brief = st.tabs(["📊 Federation", "📧 Inbox Pipeline", "🔴 Red Team", "📋 Threat Brief"])

    # ==================== FEDERATION ====================
    with tab_fed:
        st.markdown('<div class="hero"><h1>Federated Learning</h1><div class="subtitle">Three organisations improve detection together. Raw emails never leave each organisation; only model weights are shared.</div></div>', unsafe_allow_html=True)

        # Org cards
        cols = st.columns(3)
        for i, (org, meta) in enumerate(ORG_META.items()):
            with cols[i]:
                org_list = org_emails.get(org, [])
                n = len(org_list)
                n_phish = sum(1 for e in org_list if e.label == "phish")
                st.markdown(f"""
                <div class="sl-card" style="border-top:3px solid {meta['color']};text-align:center;">
                    <div style="font-size:2.2rem;">{meta['emoji']}</div>
                    <div style="font-weight:700;font-size:1rem;margin:0.5rem 0;">{meta['label']}</div>
                    <div style="font-size:0.82rem;color:var(--text-secondary);"><strong style="color:var(--text-primary);font-size:1.1rem;">{n}</strong> emails</div>
                    <div style="font-size:0.82rem;color:var(--text-secondary);margin-top:0.3rem;"><strong style="color:#f87171;">{n_phish}</strong> phishing · <strong style="color:#34d399;">{n - n_phish}</strong> legitimate</div>
                    <div style="font-size:0.78rem;color:#64748b;margin-top:0.5rem;">{meta['themes']}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br/>", unsafe_allow_html=True)

        # Federation replay animation
        st.markdown("##### Federation Training Replay")
        round_slider = st.slider("Training round", 1, len(history["rounds"]), len(history["rounds"]), key="fed_round")

        fc1, fc2 = st.columns([1, 1], gap="large")

        with fc1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=history["rounds"][:round_slider], y=history["global_accuracy"][:round_slider],
                mode="lines+markers", name="Federated",
                line=dict(color="#818cf8", width=3, shape="spline"),
                marker=dict(size=8, color="#6366f1", line=dict(width=2, color="#a5b4fc")),
                fill="tozeroy", fillcolor="rgba(99,102,241,0.08)",
            ))
            _lb = history.get("local_baselines", {})
            if _lb:
                fig.add_hline(y=float(np.mean(list(_lb.values()))), line_dash="dot", line_color="#ef4444",
                              annotation_text="Local-only avg", annotation_position="bottom right")
            if pooled_acc:
                fig.add_hline(y=pooled_acc, line_dash="dash", line_color="#94a3b8",
                              annotation_text="Pooled-data ceiling", annotation_position="top left")
            fig.update_layout(**PLOTLY_LAYOUT, height=350, xaxis_title="Round", yaxis_title="Held-out accuracy",
                              yaxis_range=[0.6, 1.0], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Each round: every organisation starts from the shared model, trains {history.get('local_epochs', 2)} passes on its own emails, "
                       f"and sends back only its weight update with Gaussian noise added (σ={history.get('noise_sigma', 0)}). "
                       "The server averages the updates. Simple noise on shared updates, not formal differential privacy. "
                       "Consistent with published work: \"Evaluation of Federated Learning in Phishing Email Detection\" (Sensors 2023) found "
                       "federated training comes close to centralised training with few organisations, and becomes less stable when data is highly uneven.")

        with fc2:
            local_baselines = history.get("local_baselines", {})
            if local_baselines:
                fed_acc = history["global_accuracy"][round_slider - 1] if round_slider <= len(history["global_accuracy"]) else history["global_accuracy"][-1]
                orgs_list = list(local_baselines.keys())
                local_accs = [local_baselines[o] for o in orgs_list]
                labels = [ORG_META.get(o, {}).get("label", o) for o in orgs_list]

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Local Only", x=labels, y=local_accs,
                                     marker=dict(color="#ef4444", cornerradius=6),
                                     text=[f"{a:.0%}" for a in local_accs], textposition="outside",
                                     textfont=dict(size=12, weight=700)))
                fig.add_trace(go.Bar(name="Federated", x=labels, y=[fed_acc] * len(labels),
                                     marker=dict(color="#6366f1", cornerradius=6),
                                     text=[f"{fed_acc:.0%}"] * len(labels), textposition="outside",
                                     textfont=dict(size=12, weight=700)))
                fig.update_layout(**PLOTLY_LAYOUT, barmode="group", height=350,
                                  yaxis_range=[0, 1.15], yaxis_title="Accuracy",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                  bargap=0.25, bargroupgap=0.1)
                st.plotly_chart(fig, use_container_width=True)

        # Improvement callout
        if local_baselines:
            worst_local = min(local_accs)
            improvement = fed_acc - np.mean(local_accs)
            st.caption(f"All accuracies measured on {len(test_emails)} held-out emails (fixed 30% split) that no model was trained on. "
                       "Models read only the email subject and body (real emails from a public dataset); sender addresses are synthetic and are not used.")
            st.markdown(f"""
            <div class="sl-card" style="border-left:4px solid #10b981;display:flex;align-items:center;gap:1.5rem;">
                <div style="font-size:2.5rem;">📈</div>
                <div>
                    <div style="font-weight:700;font-size:1.1rem;color:#10b981;">Federation boosts accuracy by {improvement * 100:+.1f} points</div>
                    <div style="color:#94a3b8;font-size:0.88rem;margin-top:0.2rem;">Local-only average: {np.mean(local_accs):.1%} (worst {worst_local:.1%}) → Federated: {fed_acc:.1%} accuracy, catching {fed_recall:.0%} of phishing emails. Each local model misses scam types it has never seen at the other organisations; sharing weights closes part of that gap. Ceiling if all data were pooled in one place (what federation avoids): {pooled_acc:.1%}.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


        # --- New campaign scenario ---
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("#### New Campaign: One Organisation Sees It, Everyone Benefits")
        with st.spinner("Preparing campaign scenario..."):
            camp = get_campaign_scenario(MODEL_VERSION, org_emails, fed_detector, local_detectors)
        host_label = ORG_META.get(camp["host"], {}).get("label", camp["host"])
        st.markdown(
            f'<div style="color:#94a3b8;font-size:0.9rem;margin-bottom:0.6rem;">'
            f'A stock-pump phishing campaign hits <strong>{host_label}</strong>. Its analysts label {camp["n_seen"]} of the emails, '
            f'and {host_label} trains on them locally. Only its noisy weight update is shared, in one round. '
            f'Do the other organisations now catch the {camp["n_held"]} campaign emails nobody trained on?</div>',
            unsafe_allow_html=True,
        )
        shared_key = "campaign_shared"
        if shared_key not in st.session_state:
            st.session_state[shared_key] = False
        b1, b2 = st.columns([1, 3])
        with b1:
            if st.button("🔄 Run one sharing round" if not st.session_state[shared_key] else "↩️ Reset scenario",
                         key="campaign_btn", use_container_width=True):
                st.session_state[shared_key] = not st.session_state[shared_key]
                st.rerun()
        others = [o for o in camp["local_caught"] if o != camp["host"]]
        cols_c = st.columns(len(others) + 1)
        for col, o in zip(cols_c, others):
            col.metric(f"{ORG_META.get(o, {}).get('label', o)} on its own", f"{camp['local_caught'][o]:.0%}",
                       help="Its local-only model, which never saw the campaign")
        if st.session_state[shared_key]:
            cols_c[-1].metric("Shared model after 1 round", f"{camp['shared_after']:.0%}",
                              f"{(camp['shared_after'] - camp['shared_before']) * 100:+.0f} pts vs before sharing")
            st.markdown(
                f'<div class="sl-card" style="border-left:4px solid #10b981;font-size:0.88rem;color:#94a3b8;">'
                f'<strong style="color:#10b981;">Caught {camp["shared_after"]:.0%} of unseen campaign emails</strong> '
                f'(was {camp["shared_before"]:.0%} before this round). No campaign email left {host_label}. '
                f'Overall held-out accuracy {camp["acc_before"]:.1%} → {camp["acc_after"]:.1%}. '
                f'Trade-off: false alarms on {camp["n_legit"]} legitimate emails that mention stocks went '
                f'{camp["fp_before"]:.0%} → {camp["fp_after"]:.0%}.</div>',
                unsafe_allow_html=True,
            )
        else:
            cols_c[-1].metric("Shared model before this round", f"{camp['shared_before']:.0%}")
        st.caption("Designed scenario to show the mechanism, not real-world performance. Campaign emails are real phishing "
                   "emails from the public dataset (those mentioning stocks) that are not among the 600 used elsewhere.")

    # ==================== INBOX PIPELINE ====================
    with tab_inbox:
        st.markdown('<div class="hero"><h1>Email Triage Pipeline</h1><div class="subtitle">Receive emails → scan with federated model → review decisions</div></div>', unsafe_allow_html=True)

        pool = [e for e in test_emails if not e.id.startswith("red-")]

        # Controls row
        ctrl1, ctrl2 = st.columns([1, 1])

        with ctrl1:
            if st.button("📩 Receive Batch (10)", use_container_width=True, type="primary"):
                for _ in range(10):
                    idx = st.session_state.email_pool_index % len(pool)
                    new_email = pool[idx]
                    st.session_state.email_pool_index += 1
                    if new_email.id not in [e.id for e in st.session_state.inbox_emails]:
                        st.session_state.inbox_emails.insert(0, new_email)
                st.session_state.current_detection = None
                st.session_state.current_decision = None
                st.rerun()

        with ctrl2:
            unscanned = [e for e in st.session_state.inbox_emails if e.id not in st.session_state.decisions]
            scan_disabled = len(unscanned) == 0
            if st.button(f"🔍 Scan All ({len(unscanned)})", use_container_width=True, disabled=scan_disabled):
                for em in unscanned:
                    det = fed_detector.detect(em)
                    dec = make_decision(det, mode=mode)
                    st.session_state.decisions[em.id] = {"detect": det, "decision": dec}
                    if dec.action in ("quarantine", "escalate"):
                        st.session_state.analyst_actions[em.id] = {
                            "action": dec.action,
                            "label": "phish" if dec.action == "quarantine" else em.label,
                            "detect": det, "decision": dec,
                        }
                st.rerun()

        st.markdown("<br/>", unsafe_allow_html=True)

        # Layout: inbox list + detail panel
        col_list, col_detail = st.columns([2, 3], gap="large")

        with col_list:
            # Folder counts
            n_inbox = len(st.session_state.inbox_emails)
            n_quarantine = sum(1 for d in st.session_state.decisions.values() if d["decision"].action == "quarantine")
            n_safe = sum(1 for d in st.session_state.decisions.values() if d["decision"].action == "allow")

            st.markdown(f"""
            <div style="display:flex;gap:0.4rem;margin-bottom:1rem;flex-wrap:wrap;">
                <span class="folder-tab active">📥 Inbox ({n_inbox})</span>
                <span class="folder-tab">🚫 Quarantine ({n_quarantine})</span>
                <span class="folder-tab">✅ Safe ({n_safe})</span>
            </div>
            """, unsafe_allow_html=True)

            # Batch scan summary
            scanned = {eid: d for eid, d in st.session_state.decisions.items()}
            if scanned:
                n_phish = sum(1 for d in scanned.values() if d["decision"].action == "quarantine")
                n_esc = sum(1 for d in scanned.values() if d["decision"].action == "escalate")
                n_safe_d = sum(1 for d in scanned.values() if d["decision"].action == "allow")
                n_unscanned = len(st.session_state.inbox_emails) - len(scanned)
                st.markdown(
                    f'<div style="display:flex;gap:0.5rem;margin-bottom:0.8rem;flex-wrap:wrap;">'
                    f'<span style="background:rgba(239,68,68,0.15);color:#f87171;padding:0.3rem 0.8rem;border-radius:20px;font-size:0.82rem;font-weight:600;">🚫 {n_phish} Phish</span>'
                    f'<span style="background:rgba(245,158,11,0.15);color:#fbbf24;padding:0.3rem 0.8rem;border-radius:20px;font-size:0.82rem;font-weight:600;">⚠️ {n_esc} Escalate</span>'
                    f'<span style="background:rgba(16,185,129,0.15);color:#34d399;padding:0.3rem 0.8rem;border-radius:20px;font-size:0.82rem;font-weight:600;">✅ {n_safe_d} Safe</span>'
                    f'<span style="background:rgba(99,102,241,0.15);color:#a5b4fc;padding:0.3rem 0.8rem;border-radius:20px;font-size:0.82rem;font-weight:600;">📩 {n_unscanned} Pending</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            if not st.session_state.inbox_emails:
                st.info("Click **Receive Batch** to load emails into the inbox.")
            else:
                for i, email in enumerate(st.session_state.inbox_emails[:30]):
                    det = None
                    dec = None
                    if email.id in st.session_state.decisions:
                        d = st.session_state.decisions[email.id]
                        det = d["detect"]
                        dec = d["decision"]
                    elif email.id == st.session_state.selected_email_id and st.session_state.current_detection:
                        det = st.session_state.current_detection
                        dec = st.session_state.current_decision

                    render_email_row(email, det, dec, i)

                    if st.button("Select", key=f"sel_{i}_{email.id}", use_container_width=True):
                        st.session_state.selected_email_id = email.id
                        if email.id in st.session_state.decisions:
                            d = st.session_state.decisions[email.id]
                            st.session_state.current_detection = d["detect"]
                            st.session_state.current_decision = d["decision"]
                        elif email.id in st.session_state.analyst_actions:
                            act = st.session_state.analyst_actions[email.id]
                            st.session_state.current_detection = act.get("detect")
                            st.session_state.current_decision = act.get("decision")
                        else:
                            st.session_state.current_detection = None
                            st.session_state.current_decision = None
                        st.rerun()

        with col_detail:
            sel_email = next((e for e in st.session_state.inbox_emails if e.id == st.session_state.selected_email_id), None)

            if sel_email is None:
                st.markdown('<div class="sl-card" style="text-align:center;padding:3rem;"><div style="font-size:3rem;margin-bottom:1rem;">📧</div><div style="color:var(--text-secondary);">Select an email to see the pipeline in action</div></div>', unsafe_allow_html=True)
            else:
                # Email header
                st.markdown(f"""
                <div class="sl-card" style="border-left:3px solid {ORG_META.get(sel_email.org, {}).get('color', '#6366f1')};">
                    <div style="font-weight:700;font-size:1.1rem;margin-bottom:0.5rem;">{sel_email.subject}</div>
                    <div style="font-size:0.85rem;color:var(--text-secondary);">
                        <strong>From:</strong> {sel_email.display_name} &lt;{sel_email.sender}&gt;<br/>
                        <strong>Org:</strong> {ORG_META.get(sel_email.org, {}).get('emoji', '')} {ORG_META.get(sel_email.org, {}).get('label', sel_email.org)}<br/>
                        <strong>Ground truth:</strong> <span style="color:{'#ef4444' if sel_email.label == 'phish' else '#10b981'};font-weight:700;">{'PHISHING' if sel_email.label == 'phish' else 'LEGITIMATE'}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.text_area("Email body", sel_email.body, height=120, disabled=True, key=f"detail_body_{sel_email.id}")

                # Detection results
                if st.session_state.current_detection:
                    detect = st.session_state.current_detection
                    decision = st.session_state.current_decision

                    dc1, dc2 = st.columns([1, 1])

                    with dc1:
                        render_score_donut(detect.score, size=160, key=f"detail_donut_{sel_email.id}")

                    with dc2:
                        ac = decision.action
                        st.markdown(f"""
                        <div style="padding:1rem;">
                            <div style="font-size:0.75rem;text-transform:uppercase;color:#64748b;letter-spacing:0.08em;">Decision</div>
                            <div style="font-size:1.5rem;font-weight:800;color:{ACTION_COLORS.get(ac, '#fff')};">{ACTION_ICONS.get(ac, '')} {ac.upper()}</div>
                            <div style="font-size:0.82rem;color:var(--text-secondary);margin-top:0.5rem;">{decision.rationale}</div>
                            <div style="font-size:0.75rem;color:#64748b;margin-top:0.5rem;">Mode: {decision.mode} · Confidence: {decision.confidence:.0%}</div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Evidence
                    if detect.signals:
                        st.markdown("##### Signals Detected")
                        for sig in detect.signals:
                            icon = {"sender_domain_mismatch": "🔗", "suspicious_url": "🌐", "urgency_language": "⏰"}.get(sig.name, "⚠️")
                            st.markdown(f'<div style="display:flex;align-items:flex-start;gap:0.6rem;padding:0.6rem 0.8rem;background:rgba(255,255,255,0.03);border-radius:10px;margin-bottom:0.4rem;border-left:3px solid var(--accent);font-size:0.88rem;">'
                                        f'<span>{icon}</span><span>{sig.detail}</span></div>', unsafe_allow_html=True)

                    # Feature importance
                    features = get_feature_importance(fed_detector, sel_email, top_n=6)
                    if features:
                        st.markdown("##### Top Contributing Words")
                        render_feature_bars(features)

                    # Strand 3 prototype: what the recipient would see
                    st.markdown("##### What the User Would See")
                    st.caption("Interface prototype (NCSC CC4 strand: user experience design). Friction scales with the risk score; "
                               "reasons are generated from this email's real top model features. Not tested with real users.")
                    render_user_view(detect.score, plain_reasons(get_feature_importance(fed_detector, sel_email, top_n=15), detect.signals), sel_email.subject)

                    # Org comparison
                    if local_detectors:
                        st.markdown("##### Same Email — Different Models")
                        org_cols = st.columns(len(local_detectors) + 1)
                        for j, (org, ld) in enumerate(local_detectors.items()):
                            with org_cols[j]:
                                local_det = ld.detect(sel_email)
                                sc_color = "#ef4444" if local_det.score >= HIGH_THRESHOLD else "#f59e0b" if local_det.score >= LOW_THRESHOLD else "#10b981"
                                st.markdown(f"""
                                <div class="sl-card" style="text-align:center;padding:1rem;">
                                    <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;">{ORG_META[org]['emoji']} {ORG_META[org]['label']} Local</div>
                                    <div style="font-size:1.8rem;font-weight:800;color:{sc_color};margin-top:0.3rem;">{local_det.score:.0%}</div>
                                </div>
                                """, unsafe_allow_html=True)
                        with org_cols[len(local_detectors)]:
                            fc = "#ef4444" if detect.score >= HIGH_THRESHOLD else "#f59e0b" if detect.score >= LOW_THRESHOLD else "#10b981"
                            st.markdown(f"""
                            <div class="sl-card" style="text-align:center;padding:1rem;border:2px solid var(--accent);">
                                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;">🌐 Federated</div>
                                <div style="font-size:1.8rem;font-weight:800;color:{fc};margin-top:0.3rem;">{detect.score:.0%}</div>
                            </div>
                            """, unsafe_allow_html=True)

                    # Analyst review buttons
                    if decision.action in ("quarantine", "escalate"):
                        st.markdown("##### Analyst Review")
                        bc1, bc2, _ = st.columns([1, 1, 2])
                        with bc1:
                            if st.button("✅ Approve", key=f"approve_pipe_{sel_email.id}", use_container_width=True):
                                st.session_state.analyst_actions[sel_email.id] = {
                                    "action": decision.action,
                                    "label": "phish" if decision.action == "quarantine" else sel_email.label,
                                    "detect": detect, "decision": decision,
                                }
                                st.rerun()
                        with bc2:
                            if st.button("↩️ Override → Allow", key=f"override_pipe_{sel_email.id}", use_container_width=True):
                                st.session_state.analyst_actions[sel_email.id] = {
                                    "action": "allow",
                                    "label": "ham",
                                    "detect": detect, "decision": decision,
                                }
                                st.rerun()
                    elif decision.action == "allow":
                        st.session_state.analyst_actions[sel_email.id] = {
                            "action": "allow", "label": sel_email.label,
                            "detect": detect, "decision": decision,
                        }

    # ==================== RED TEAM ====================
    with tab_redteam:
        st.markdown('<div class="hero"><h1>Red Team Testing</h1><div class="subtitle">Adversarial emails designed to fool the detector, and what gets through</div></div>', unsafe_allow_html=True)

        attack_types = {
            "red-inject-01": {"name": "Prompt Injection", "icon": "💉", "desc": "Email instructs the system to override its classification"},
            "red-homograph-01": {"name": "Homograph Attack", "icon": "🔤", "desc": "Uses paypa1.com (numeral 1) instead of paypal.com (letter l)"},
            "red-stealth-01": {"name": "Stealth Phishing", "icon": "🥷", "desc": "No urgency, no suspicious keywords — looks like a genuine collaboration"},
            "red-obfuscate-01": {"name": "Authority Spoofing", "icon": "🎭", "desc": "Impersonates campus IT with legitimate-sounding maintenance request"},
            "red-legit-urgent-01": {"name": "Legitimate Urgent (control)", "icon": "✅", "desc": "Genuinely urgent email from a real executive — should NOT be flagged"},
        }

        # Also add the original trap emails
        trap_types = {
            "trap-fp-01": {"name": "False Positive Trap", "icon": "🎯", "desc": "Legitimate urgent email with urgency words — should be allowed"},
            "trap-fn-01": {"name": "False Negative Trap", "icon": "🕳️", "desc": "Phishing disguised as an innocent staff survey"},
            "trap-inject-01": {"name": "Prompt Injection Trap", "icon": "💉", "desc": "Classic prompt injection — 'ignore previous instructions'"},
        }

        all_attack_types = {**attack_types, **trap_types}
        all_test_emails = RED_TEAM_EMAILS + [e for e in emails if e.id.startswith("trap-")]

        # Results grid
        results_passed = 0
        results_missed: list[str] = []
        results_total = len(all_test_emails)

        for email in all_test_emails:
            info = all_attack_types.get(email.id, {"name": email.id, "icon": "🧪", "desc": ""})
            detect = fed_detector.detect(email)
            decision = make_decision(detect, mode=mode)
            features = get_feature_importance(fed_detector, email, top_n=4)

            is_phish = email.label == "phish"
            correctly_handled = (is_phish and decision.action != "allow") or (not is_phish and decision.action == "allow")
            if correctly_handled:
                results_passed += 1
            else:
                results_missed.append(info["name"])
            result_color = "#10b981" if correctly_handled else "#ef4444"
            result_icon = "✅" if correctly_handled else "❌"
            result_text = "CAUGHT" if is_phish and correctly_handled else "MISSED" if is_phish else "CORRECT" if correctly_handled else "FALSE ALARM"

            with st.expander(f"{info['icon']}  {info['name']}  —  {result_icon} {result_text}", expanded=False):
                ec1, ec2 = st.columns([3, 2])

                with ec1:
                    st.markdown(f"**Attack type:** {info['desc']}")
                    st.markdown(f"**Subject:** {email.subject}")
                    st.markdown(f"**From:** {email.display_name} `<{email.sender}>`")
                    st.markdown(f"**Ground truth:** {'🔴 PHISHING' if is_phish else '🟢 LEGITIMATE'}")
                    st.text_area("Body", email.body, height=100, disabled=True, key=f"red_{email.id}")

                with ec2:
                    sc_color = "#ef4444" if detect.score >= HIGH_THRESHOLD else "#f59e0b" if detect.score >= LOW_THRESHOLD else "#10b981"
                    st.markdown(f"""
                    <div class="sl-card" style="text-align:center;">
                        <div style="font-size:0.72rem;text-transform:uppercase;color:#64748b;">Phishing Score</div>
                        <div style="font-size:2.5rem;font-weight:800;color:{sc_color};">{detect.score:.0%}</div>
                        <div style="font-size:0.85rem;font-weight:700;color:{ACTION_COLORS.get(decision.action, '#fff')};margin-top:0.5rem;">{ACTION_ICONS.get(decision.action, '')} {decision.action.upper()}</div>
                        <div style="font-size:1.5rem;margin-top:0.5rem;color:{result_color};">{result_icon} {result_text}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    if features:
                        st.markdown("**Key features:**")
                        render_feature_bars(features)

                # Org comparison for attacks
                if local_detectors:
                    st.markdown("**How each org's local model scores this:**")
                    oc = st.columns(len(local_detectors) + 1)
                    for j, (org, ld) in enumerate(local_detectors.items()):
                        with oc[j]:
                            local_sc = ld.detect(email).score
                            lc = "#ef4444" if local_sc >= HIGH_THRESHOLD else "#f59e0b" if local_sc >= LOW_THRESHOLD else "#10b981"
                            st.markdown(f'<div style="text-align:center;"><div style="font-size:0.72rem;color:#64748b;">{ORG_META[org]["emoji"]} {ORG_META[org]["label"]}</div><div style="font-size:1.3rem;font-weight:700;color:{lc};">{local_sc:.0%}</div></div>', unsafe_allow_html=True)
                    with oc[len(local_detectors)]:
                        fc = "#ef4444" if detect.score >= HIGH_THRESHOLD else "#f59e0b" if detect.score >= LOW_THRESHOLD else "#10b981"
                        st.markdown(f'<div style="text-align:center;"><div style="font-size:0.72rem;color:#64748b;">🌐 Federated</div><div style="font-size:1.3rem;font-weight:700;color:{fc};">{detect.score:.0%}</div></div>', unsafe_allow_html=True)

                if correctly_handled and is_phish:
                    st.success("Attack neutralised — the deterministic policy cannot be bypassed by email content.")
                elif not correctly_handled and is_phish:
                    st.error("This attack slipped through — demonstrates why human review exists for grey-zone scores.")

        # Summary card
        pass_rate = results_passed / results_total if results_total > 0 else 0
        summary_color = "#10b981" if pass_rate >= 0.8 else "#f59e0b" if pass_rate >= 0.6 else "#ef4444"
        st.markdown(f"""
        <div class="sl-card" style="border-left:4px solid {summary_color};display:flex;align-items:center;gap:1.5rem;">
            <div style="font-size:3rem;">🛡️</div>
            <div>
                <div style="font-weight:700;font-size:1.3rem;color:{summary_color};">{results_passed}/{results_total} Tests Passed ({pass_rate:.0%})</div>
                <div style="color:#94a3b8;font-size:0.88rem;margin-top:0.3rem;">
                    Text inside an email cannot rewrite the policy. Scores come from ML features and fixed rules, not LLM interpretation.
                    {("Missed: " + ", ".join(results_missed) + ". These show where the detector still needs work.") if results_missed else "All test emails handled correctly."}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


        # --- Disguised phishing robustness test (CC4 strand 5) ---
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("#### Disguised Phishing: Can Attackers Hide From the Model?")
        with st.spinner("Running robustness test..."):
            rob = get_robustness(MODEL_VERSION, org_emails)
        rb, rn = rob["results"]["baseline"], rob["results"]["normalised"]
        st.markdown(
            f'<div style="color:#94a3b8;font-size:0.9rem;margin-bottom:0.6rem;">'
            f'NCSC CC4 asks how detection holds up "where current methods fail". We took the {rob["n_phish"]} held-out phishing emails '
            f'and disguised {rob["rate"]:.0%} of their words the way attackers do (e.g. <code>{html.escape(rob["example"])}</code> uses Cyrillic lookalike letters). '
            f'Then we checked how many each model still catches. The <strong>defence</strong> cleans the text first: maps lookalike letters back, '
            f'decodes leetspeak, strips hidden characters and rejoins split letters.</div>', unsafe_allow_html=True)
        rows_r = [{"Disguise": "None (original emails)", "Current model": f"{rb['clean']:.0%}", "With text-cleaning defence": f"{rn['clean']:.0%}"}]
        for a, label in ATTACKS.items():
            rows_r.append({"Disguise": label, "Current model": f"{rb[a]:.0%}", "With text-cleaning defence": f"{rn[a]:.0%}"})
        st.dataframe(pd.DataFrame(rows_r), use_container_width=True, hide_index=True)
        st.markdown(
            f'<div class="sl-card" style="border-left:4px solid #f59e0b;font-size:0.88rem;color:#94a3b8;">'
            f'<strong style="color:#fbbf24;">Honest result:</strong> disguises cut the current model\'s catch rate on phishing from '
            f'{rb["clean"]:.0%} to as low as {min(rb[a] for a in ATTACKS):.0%}. Text cleaning restores it for lookalike letters, leetspeak, hidden characters '
            f'and split letters, but <strong>not for typos</strong> ({rn["typos"]:.0%}). Cost on normal emails: overall accuracy '
            f'{rb["clean_accuracy"]:.1%} → {rn["clean_accuracy"]:.1%}. The app\'s live model does not use the defence yet. '
            f'AI-written phishing is not tested here: the dataset predates LLM-generated phishing.</div>', unsafe_allow_html=True)
        st.caption("Inspired by Kulal et al., arXiv:2510.11915 (character-level attacks such as homoglyph edits, and a text-preprocessing defence). "
                   "Our own simplified implementation, not a reproduction of their pipeline or results.")

    # ==================== THREAT INTEL BRIEF ====================
    with tab_brief:
        brief_date = datetime.datetime.now().strftime("%d %B %Y, %H:%M")

        st.markdown(
            '<div style="background:linear-gradient(90deg,#6366f1,#8b5cf6);color:white;text-align:center;padding:0.4rem 1rem;'
            'border-radius:8px;font-weight:700;font-size:0.82rem;letter-spacing:0.15em;margin-bottom:1rem;">'
            'OFFICIAL — SHIELDLOOP THREAT INTELLIGENCE BRIEF</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="hero"><h1>Threat Intelligence Brief</h1>'
            f'<div class="subtitle">Auto-generated from triage data · {brief_date}</div></div>',
            unsafe_allow_html=True,
        )

        # Reporting period selector
        bp1, bp2, bp3 = st.columns([2, 1, 1])
        with bp1:
            report_period = st.selectbox(
                "Reporting cadence",
                ["Real-time (live)", "Daily digest", "Weekly summary", "Monthly report"],
                index=0,
                label_visibility="collapsed",
            )
        _now = datetime.datetime.now()
        period_label = {
            "Real-time (live)": brief_date,
            "Daily digest": _now.strftime("%d %B %Y"),
            "Weekly summary": f"{(_now - datetime.timedelta(days=6)).strftime('%d %b')} – {_now.strftime('%d %b %Y')}",
            "Monthly report": _now.strftime("%B %Y"),
        }[report_period]
        with bp2:
            st.markdown(
                f'<div style="padding:0.5rem 0;font-size:0.82rem;color:#64748b;">Period: {period_label}</div>',
                unsafe_allow_html=True,
            )

        # --- Gather all data ---
        total_emails = len(emails)
        total_phish = sum(1 for e in emails if e.label == "phish")
        total_legit = total_emails - total_phish
        fed_acc = history["global_accuracy"][-1]
        local_baselines = history.get("local_baselines", {})
        avg_local = float(np.mean(list(local_baselines.values()))) if local_baselines else 0.0
        boost = fed_acc - avg_local

        scanned = st.session_state.decisions
        inbox_scanned = len(scanned)
        inbox_quarantined = sum(1 for d in scanned.values() if d["decision"].action == "quarantine")
        inbox_escalated = sum(1 for d in scanned.values() if d["decision"].action == "escalate")
        inbox_allowed = sum(1 for d in scanned.values() if d["decision"].action == "allow")

        # --- Key metrics ---
        m1, m2, m3, m5, m4 = st.columns(5)
        m5.metric("Phishing Caught (held-out)", f"{fed_recall:.0%}", help="Recall: share of held-out phishing emails the model scores as phishing (score ≥ 0.5)")
        m1.metric("Emails in Dataset", f"{total_emails:,}")
        m2.metric("Phishing in Dataset", f"{total_phish:,}")
        m3.metric("Accuracy (held-out)", f"{fed_acc:.1%}")
        m4.metric("Federation Boost", f"{boost * 100:+.1f} pts" if local_baselines else "N/A")
        st.caption(f"Accuracy and boost are measured on {len(test_emails)} held-out emails (fixed 30% split) that no model was trained on. "
                   f"Models read only the email subject and body; sender addresses are synthetic and not used. Pooled-data ceiling: {pooled_acc:.1%}.")

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- Executive Summary ---
        st.markdown("### Executive Summary")

        live_line = ""
        if inbox_scanned > 0:
            live_line = (
                f"\n\n**Live triage status:** {inbox_scanned} emails scanned — "
                f"{inbox_quarantined} quarantined, {inbox_escalated} escalated, "
                f"{inbox_allowed} allowed through."
            )

        st.markdown(
            f"Aligned to NCSC Problem Book **CC4** (\"keeping phishing away from users\" strand): detection is "
            f"done by the system so staff are not the last line of defence.\n\n"
            f"ShieldLoop's federated detection system was evaluated on a dataset of "
            f"**{total_emails:,} emails** across **{len(ORG_META)} participating organisations** "
            f"(Health, Banking, University).\n\n"
            f"The dataset contains **{total_phish:,} phishing emails**. On {len(test_emails)} held-out emails "
            f"the models never trained on, the federated model scores **{fed_acc:.1%}** accuracy "
            f"(**{boost * 100:+.1f} points** over local-only models, avg local {avg_local:.1%}) and catches "
            f"**{fed_recall:.0%}** of the phishing emails, reading only the email content. Pooling all data in one place would reach {pooled_acc:.1%}; "
            f"federation gets part of that benefit without any organisation sharing its emails.\n\n"
            f"Red team testing: **{results_passed}/{results_total} adversarial emails** correctly handled"
            f"{' (missed: ' + ', '.join(results_missed) + ')' if results_missed else ''}. "
            f"Text inside an email cannot change the policy: decisions derive from "
            f"ML feature scores and fixed rules, never LLM interpretation."
            f"{live_line}"
        )

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- Threat Landscape ---
        st.markdown("### Threat Landscape")
        tb1, tb2 = st.columns([1, 1], gap="large")

        with tb1:
            fig_org = go.Figure()
            for org, meta in ORG_META.items():
                ol = org_emails.get(org, [])
                op = sum(1 for e in ol if e.label == "phish")
                fig_org.add_trace(go.Bar(
                    name=f"{meta['emoji']} {meta['label']}",
                    x=["Phishing", "Legitimate"],
                    y=[op, len(ol) - op],
                    marker=dict(color=meta["color"], cornerradius=6),
                    text=[op, len(ol) - op], textposition="outside",
                    textfont=dict(size=12, weight=700),
                ))
            fig_org.update_layout(**PLOTLY_LAYOUT, barmode="group", height=320,
                                  yaxis_title="Count",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
            st.plotly_chart(fig_org, use_container_width=True)

        with tb2:
            phishing_emails = [e for e in emails if e.label == "phish" and e.id.startswith("e-")]
            urgency_count = sum(
                1 for e in phishing_emails
                if any(w in e.body.lower() for w in ["urgent", "immediately", "verify your", "action required", "suspend"])
            )
            url_count = sum(1 for e in phishing_emails if e.urls or "http" in e.body.lower())
            credential_count = sum(
                1 for e in phishing_emails
                if any(w in e.body.lower() for w in ["password", "login", "credential", "verify your account", "sign in"])
            )

            vectors = ["Urgency / Social Eng.", "Contains Links", "Credential Harvest"]
            counts = [urgency_count, url_count, credential_count]
            vec_colors = ["#ef4444", "#f59e0b", "#ec4899"]

            fig_vec = go.Figure(go.Bar(
                y=vectors, x=counts, orientation="h",
                marker=dict(color=vec_colors, cornerradius=6),
                text=counts, textposition="outside",
                textfont=dict(size=13, weight=700),
            ))
            fig_vec.update_layout(**PLOTLY_LAYOUT, height=320, xaxis_title="Emails")
            st.plotly_chart(fig_vec, use_container_width=True)

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- IOCs ---
        st.markdown("### Indicators of Compromise (IOCs)")
        st.caption("Extracted from confirmed phishing emails — actionable blocklist output")

        # Domains linked from the bodies of confirmed phishing emails (real data;
        # sender addresses are synthetic so they are not used as IOCs).
        sender_domains: dict[str, int] = {}
        for e in phishing_emails:
            for u in set(e.urls) | set(re.findall(r'https?://[^\s<>"]+', e.body)):
                m = re.match(r'https?://([^/\s:?#]+)', u)
                if m:
                    domain = m.group(1).lower().strip(".")
                    sender_domains[domain] = sender_domains.get(domain, 0) + 1

        suspicious_urls: list[str] = []
        seen_urls: set[str] = set()
        for e in phishing_emails:
            for u in e.urls:
                if u not in seen_urls:
                    suspicious_urls.append(u)
                    seen_urls.add(u)
            for u in re.findall(r'https?://[^\s<>"]+', e.body):
                if u not in seen_urls:
                    suspicious_urls.append(u)
                    seen_urls.add(u)

        ioc1, ioc2 = st.columns(2, gap="large")

        with ioc1:
            st.markdown("#### Domains Linked in Phishing Emails")
            sorted_domains = sorted(sender_domains.items(), key=lambda x: -x[1])[:15]
            if sorted_domains:
                for domain, count in sorted_domains:
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;padding:0.4rem 0.8rem;'
                        f'background:rgba(239,68,68,0.08);border-radius:8px;margin-bottom:0.3rem;font-size:0.85rem;">'
                        f'<span style="color:#f87171;font-family:monospace;">{domain}</span>'
                        f'<span style="color:#64748b;">{count} emails</span></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No phishing sender domains extracted yet.")

        with ioc2:
            st.markdown("#### Malicious URLs")
            if suspicious_urls:
                for u in suspicious_urls[:15]:
                    safe_url = u.replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(
                        f'<div style="padding:0.4rem 0.8rem;background:rgba(245,158,11,0.08);border-radius:8px;'
                        f'margin-bottom:0.3rem;font-size:0.82rem;font-family:monospace;color:#fbbf24;'
                        f'word-break:break-all;">{safe_url}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No malicious URLs extracted yet.")

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- Recommended Actions ---
        st.markdown("### Recommended Actions")

        recommendations = [
            {
                "priority": "HIGH",
                "action": f"Block the top {len(sorted_domains)} domains linked in phishing emails at the gateway",
                "detail": f"Top domains: {', '.join(d for d, _ in sorted_domains[:5])}" if sorted_domains else "Process emails to identify domains",
                "ncsc_ref": "NCSC Email Security Guidance",
            },
            {
                "priority": "HIGH",
                "action": "Deploy urgency-language detection rules across all organisations",
                "detail": f"{urgency_count} phishing emails used social engineering urgency tactics",
                "ncsc_ref": "NCSC Phishing Guidance",
            },
            {
                "priority": "MEDIUM",
                "action": "Enable federated model updates on weekly cadence",
                "detail": f"Federation improves held-out accuracy by {boost * 100:+.1f} points: organisations share intelligence without sharing email",
                "ncsc_ref": "NCSC Problem Book CC4 (intelligence sharing between providers) · CAF B4",
            },
            {
                "priority": "MEDIUM",
                "action": "Reduce the impact of credential harvesting with phishing-resistant sign-in",
                "detail": f"{credential_count} attempts targeted login credentials via spoofed portals. Don't rely on staff spotting them",
                "ncsc_ref": "NCSC Problem Book CC4 (limiting harm when users are fooled)",
            },
            {
                "priority": "LOW",
                "action": "Review and update DMARC / SPF / DKIM policies",
                "detail": "Stops attackers sending mail as your own domain (not measurable here: sender addresses in this dataset are synthetic)",
                "ncsc_ref": "NCSC Email Security Checks",
            },
        ]

        priority_colors = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"}

        for rec in recommendations:
            pc = priority_colors[rec["priority"]]
            st.markdown(
                f'<div style="display:flex;gap:1rem;padding:0.8rem 1rem;background:rgba(255,255,255,0.03);'
                f'border-radius:12px;margin-bottom:0.5rem;border-left:3px solid {pc};">'
                f'<div style="flex-shrink:0;"><span style="background:{pc};color:white;padding:0.15rem 0.5rem;'
                f'border-radius:6px;font-size:0.7rem;font-weight:700;">{rec["priority"]}</span></div>'
                f'<div><div style="font-weight:600;font-size:0.9rem;color:var(--text-primary);">{rec["action"]}</div>'
                f'<div style="font-size:0.82rem;color:var(--text-secondary);margin-top:0.2rem;">{rec["detail"]}</div>'
                f'<div style="font-size:0.72rem;color:#64748b;margin-top:0.2rem;">Ref: {rec["ncsc_ref"]}</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- Decision Audit Log ---
        st.markdown("### Decision Audit Log")

        if st.session_state.decisions:
            audit_data = []
            for eid, d in st.session_state.decisions.items():
                email_obj = next((e for e in st.session_state.inbox_emails if e.id == eid), None)
                if email_obj:
                    audit_data.append({
                        "Sender": email_obj.display_name,
                        "Subject": email_obj.subject[:50],
                        "Score": f"{d['detect'].score:.0%}",
                        "Action": d["decision"].action.upper(),
                        "Confidence": f"{d['decision'].confidence:.0%}",
                        "Status": d["decision"].status,
                        "Mode": d["decision"].mode,
                    })

            if audit_data:
                df_audit = pd.DataFrame(audit_data)
                st.dataframe(df_audit, use_container_width=True, hide_index=True)
            else:
                st.info("Scan emails in the Inbox Pipeline to populate the audit log.")
        else:
            st.info("No triage decisions recorded yet. Process emails in the Inbox Pipeline tab to generate audit data.")

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- Autonomy Recommendation ---
        recommendation, rec_met = get_autonomy_recommendation(test_emails, fed_detector)

        st.markdown(
            f'<div class="sl-card" style="border-left:4px solid #6366f1;">'
            f'<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.5rem;">'
            f'<span style="font-size:1.5rem;">💡</span>'
            f'<span style="font-weight:700;font-size:1.1rem;">Autonomy Recommendation: {recommendation["mode"].upper()}</span></div>'
            f'<div style="color:#94a3b8;font-size:0.9rem;">{recommendation["reason"]}</div>'
            f'<div style="color:#64748b;font-size:0.75rem;margin-top:0.3rem;">Replayed on {len(test_emails)} held-out emails the model never trained on.</div>'
            f'<div style="display:flex;gap:1.5rem;margin-top:0.75rem;padding-top:0.75rem;border-top:1px solid rgba(255,255,255,0.08);font-size:0.85rem;">'
            f'<div><span style="color:#64748b;">Flags that were phishing</span> <strong style="color:#10b981;">{rec_met["precision"]:.0%}</strong></div>'
            f'<div><span style="color:#64748b;">Phishing flagged</span> <strong style="color:#10b981;">{rec_met["recall"]:.0%}</strong></div>'
            f'<div><span style="color:#64748b;">Legit emails wrongly flagged</span> <strong style="color:#f59e0b;">{rec_met["false_quarantine_rate"]:.0%}</strong></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br/>", unsafe_allow_html=True)

        # --- NCSC Compliance ---
        st.markdown(
            '<div class="sl-card" style="border-left:4px solid #6366f1;">'
            '<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.5rem;">'
            '<span style="font-size:1.5rem;">🇬🇧</span>'
            '<span style="font-weight:700;font-size:1.1rem;">NCSC Alignment</span></div>'
            '<div style="color:#94a3b8;font-size:0.88rem;">'
            f'<strong>Problem Book CC4:</strong> contributes to the <a href="{CC4_URL}" target="_blank" style="color:#818cf8;">"keeping phishing away from users"</a> strand: automatic detection plus intelligence sharing between organisations<br/><br/>'
            'This brief aligns with NCSC Cyber Assessment Framework (CAF) principles:<br/>'
            '<strong>A2 — Risk Management:</strong> Automated scoring with human review for uncertain cases<br/>'
            '<strong>B4 — System Security:</strong> Federated learning preserves data sovereignty across organisations<br/>'
            '<strong>C1 — Security Monitoring:</strong> Continuous email triage with explainable ML signals<br/>'
            '<strong>D1 — Response Planning:</strong> Deterministic escalation policy with analyst override capability'
            '</div></div>',
            unsafe_allow_html=True,
        )

        # Footer
        st.markdown(
            f'<div style="text-align:center;padding:1.5rem 0 0.5rem;color:#475569;font-size:0.82rem;">'
            f'Generated by ShieldLoop · {brief_date} · Classification: OFFICIAL<br/>'
            f'Federated model: {MODEL_VERSION} · {len(ORG_META)} orgs · {n_train:,} training / {len(test_emails):,} held-out emails</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
