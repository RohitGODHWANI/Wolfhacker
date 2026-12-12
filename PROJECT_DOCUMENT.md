# ShieldLoop: Federated Phishing Defence

*Project document. Written from the code and data as they stood on 12 December 2026.*

---

## 1. The problem and how ShieldLoop fits

### The NCSC problem

ShieldLoop responds to the NCSC Problem Book challenge **CC4: "How do we make phishing a thing of the past?"**
(https://www.ncsc.gov.uk/collection/problem-book/cross-cutting/cc4-make-phishing-thing-past).

The NCSC's argument is that telling users to spot phishing doesn't work. With enough attempts, an attacker will always fool someone. It isn't the user's fault, and computers should do the heavy lifting instead.

CC4 has five strands. ShieldLoop does not claim to solve phishing. It contributes to some strands and leaves others alone:

| CC4 strand | What ShieldLoop does | Coverage |
|---|---|---|
| 1. Keep phishing away from users ("mechanisms to transfer intelligence between service providers", automatic detection) | Automatic detection, plus multi-round **federated learning**: three organisations improve one shared model without sharing emails. Includes a new-campaign demo. | **Main contribution** |
| 2. Mitigating successful phishing (FIDO2, passwordless, brand-impersonation detection) | A recommendation in the Threat Brief only. | Not built |
| 3. User experience design for risky decisions | "What the User Would See": a warning that scales with risk, with reasons taken from the model. | Prototype (not tested with real users) |
| 4. Security architecture that assumes users will be tricked | Quarantine can be undone, a human approves uncertain cases, and a deterministic policy decides actions (not an LLM). | Minor |
| 5. Misuse of technology advances (AI-generated phishing, new attacks) | A disguised-phishing robustness test and a text-cleaning defence. AI-written phishing is **not** tested. | Partial |

**One-line pitch:** CC4 asks for mechanisms to transfer intelligence between providers. ShieldLoop shows organisations improving a shared phishing detector together while each one's emails stay on its own side.

---

## 2. Architecture and data flow

### Diagram

```mermaid
flowchart TD
    A[Public dataset<br/>~18k real emails<br/>zefang-liu/phishing-email-dataset] --> B[generate_emails.py<br/>600 emails, 3 orgs by topic, non-IID<br/>+ 8 red-team / trap emails]
    B --> C[split_holdout<br/>fixed 70/30 per org, seed 42<br/>red-team emails excluded]
    C -->|70% train, per org| D1[Bank local data]
    C -->|70% train, per org| D2[Health local data]
    C -->|70% train, per org| D3[University local data]
    C -->|30% held-out, 180 emails| H[Held-out evaluation set]

    subgraph FED[Federated averaging: 15 rounds]
        S[Server: shared model weights]
        D1 -->|local SGD, 2 passes| U1[Update + Gaussian noise]
        D2 -->|local SGD, 2 passes| U2[Update + Gaussian noise]
        D3 -->|local SGD, 2 passes| U3[Update + Gaussian noise]
        U1 --> S
        U2 --> S
        U3 --> S
        S -->|weighted average, sent back| D1
        S --> D2
        S --> D3
    end

    S --> M[Federated detector]
    H --> E[Accuracy, recall, local vs federated vs pooled]
    M --> E
    M --> I[Inbox Pipeline<br/>score -> deterministic policy -> analyst]
    I --> UX[What the User Would See<br/>friction scaled to risk]
    M --> R[Red Team + disguised-phishing test]
    M --> CAMP[New-campaign scenario]
    M --> T[Threat Brief<br/>metrics, IOCs, recommendations, audit log]
    I --> T
```

### Step by step

1. **Dataset.** `generate_emails.py` loads a public CSV of about 18,000 real emails: phishing, spam and safe emails from Enron, Nazario, CEAS, SpamAssassin and others. It downloads the file from Hugging Face the first time and caches it at `data/phishing_dataset.csv`.

2. **Three organisations (non-IID).** Each email is assigned to Bank, Health or University by keyword topic. Finance words go to Bank, medical words to Health, academic words to University, and emails with no match are spread by hash. This gives each organisation a different mix of scams, which is the situation where sharing helps. The app uses up to 200 emails per organisation (608 including 8 hand-written red-team and trap emails).

3. **Sender addresses are synthetic.** The dataset has no headers, so sender addresses and display names were made up, and they were generated from the label. That would leak the answer, so **the model never uses the sender**. It reads only the subject and body.

4. **Held-out split.** `split_holdout` keeps a fixed, seeded 30% of each organisation's emails out of training, stratified by label. That is 180 held-out emails and 425 training emails. Red-team and trap emails are excluded from both sets. Every accuracy figure in the app is measured on these 180 emails.

5. **Features.** `_extract_text` builds one string per email: the subject twice (to give it extra weight), the body, URL-domain tokens, an urgency marker for each urgency phrase found, plus markers for "contains a URL" and "contains a card number". A `HashingVectorizer` turns this into word 1- to 3-gram counts in 65,536 hashed buckets, and each row is L2-normalised.

6. **Model.** A linear logistic-regression classifier trained with stochastic gradient descent (`SGDClassifier`, log loss). Classes are weighted so phishing and safe count equally.

7. **Federated averaging (FedAvg), 15 rounds** (`train_federated`). In each round:
   - every organisation starts from the current shared weights;
   - it trains 2 passes over its own emails;
   - it sends back only the **change** in its weights, with Gaussian noise added (σ = 0.01);
   - the server averages the updates, weighted by each organisation's number of emails, and sends the new shared model back.

   Raw emails never leave an organisation. The noise is simple noise on shared updates. It is **not** formal differential privacy.

8. **Baselines, using the same training procedure:**
   - **Local-only:** each organisation trains on its own emails alone.
   - **Pooled ceiling:** one model trained on everyone's emails in one place. This is what federation avoids, so it is the best case to compare against.

9. **Inbox Pipeline.** Held-out emails arrive in batches of 10 and are scored by the federated model. Then the deterministic policy in `agent.py` decides:
   - score below 0.3: **allow**
   - score from 0.3 to 0.7: **escalate** to an analyst
   - score 0.7 or above: **quarantine** (in approve mode, an analyst confirms)

   The analyst can approve or override, and each action is logged.

10. **What the User Would See.** For the selected email, the app shows what the recipient would see. Below 0.3 there is no interruption. From 0.3 to 0.7 there is a caution banner. At 0.7 or above there is a warning page where "Report" and "Go back" are prominent and "Proceed anyway" is a small link. The reasons are generated from that email's real top model features.

11. **Red Team.** 8 hand-written adversarial and trap emails (prompt injection, homograph, stealth, authority spoofing, a legitimate urgent control, and three traps) are scored by the model and policy. Then the **disguised-phishing test** re-scores the 73 held-out phishing emails after half their words have been disguised.

12. **Threat Brief.** A one-page summary built from the live model, the labelled dataset and the analyst's inbox decisions: key metrics, executive summary, threat landscape, IOCs, recommendations, decision audit log, the autonomy recommendation and NCSC alignment.

---

## 3. Technologies and libraries

| Technology | Version tested | What it is used for |
|---|---|---|
| Python | 3.12 | Everything |
| Streamlit | 1.68 | The web app: tabs, buttons, metrics, caching (`st.cache_resource`) |
| scikit-learn | 1.10 | `HashingVectorizer` for text features, `SGDClassifier` for the logistic-regression model, `normalize`, English stop-word list |
| NumPy | 2.5 | Weight vectors, federated averaging, Gaussian noise, metrics |
| pandas | 3.1 | Loading the CSV and building tables in the UI |
| Plotly | 7.2 | Charts: federation rounds, local vs federated bars, threat landscape |
| joblib | 1.6 | Caching trained models and federation history in `data/models/` |
| Hugging Face dataset | n/a | Source of the real emails (`zefang-liu/phishing-email-dataset`, LGPL-3.0) |

Dependencies are listed in `requirements.txt`. No LLM is used anywhere in the detection or decision path.

---

## 4. Code map

| File | Lines | What it does |
|---|---|---|
| `app.py` | ~1,220 | The Streamlit app: CC4 banner, sidebar, the four tabs, all charts and text. Every number is computed from the live model. |
| `detector.py` | ~470 | Feature extraction, `LocalDetector` model, `split_holdout` (70/30), `train_federated` (multi-round FedAvg with noise), `run_federation` (trains and caches everything plus baselines), `run_campaign_scenario` (new-campaign demo), explainability helpers. |
| `generate_emails.py` | ~365 | Downloads and cleans the dataset, assigns emails to organisations, makes synthetic senders, defines the red-team and trap emails. |
| `agent.py` | ~110 | Deterministic decision policy: allow, escalate or quarantine from the score, mode and thresholds (0.3 / 0.7 / 0.9). Also handles overrides. |
| `harness.py` | ~150 | Replays held-out emails through each autonomy mode, computes flag rates and costs, and recommends a mode. |
| `robustness.py` | ~120 | Disguise attacks (lookalike letters, leetspeak, zero-width characters, split letters, typos), the text-cleaning defence, and the robustness test. |
| `data_contract.py` | ~70 | Shared record types: `Email`, `Detect`, `Signal`, `TopFeature`, `Decision`. |
| `data/` | | `phishing_dataset.csv` (cached dataset) and `models/` (cached trained models). |

---

## 5. The four tabs, and how to run the app

### Running it

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open http://localhost:8501. The **first load takes about 30 seconds** while the models train and the scenarios run. After that, everything is cached.

### What each tab shows

**Federation**
- Organisation cards.
- The rounds chart: held-out accuracy climbing over 15 rounds, with lines for the local-only average and the pooled ceiling.
- Local vs federated bars, and the boost callout.
- **New-campaign demo:** click "Run one sharing round". Health has labelled 120 real stock-pump phishing emails and shares only its noisy update. The demo then measures how many of 180 different campaign emails, which no model trained on, are caught.

**Inbox Pipeline**
- "Receive Batch (10)", then "Scan All".
- Select an email to see its score, the decision and its reasons, the top contributing words, "What the User Would See", and how each organisation's own model would score it.
- Approve or Override the decision.

**Red Team**
- 8 adversarial and trap emails, each with its verdict and reasons.
- The disguised-phishing table: current model vs the text-cleaning defence, for each type of disguise.

**Threat Brief**
- Metrics, executive summary, threat landscape, IOCs (domains linked inside phishing emails), recommendations with NCSC references, the decision audit log, the autonomy recommendation and NCSC alignment.

---

## 6. Key numbers, how they are computed, and caveats

All of these are measured on the **180 held-out emails** unless noted. They are produced by the code each time the app trains.

| Number | Value | How it is computed | Caveat |
|---|---|---|---|
| Federated accuracy | **90.0%** | Share of the 180 held-out emails the federated model labels correctly (score ≥ 0.5) after 15 rounds | Small test set: one email is about 0.6 points |
| Phishing caught (recall) | **77%** | Share of the 73 held-out phishing emails scored ≥ 0.5 | Lower than accuracy: about 1 in 4 phishing emails is scored as safe at 0.5 |
| Local-only accuracy | **80.6%** average (Health 84.4%, Bank 86.7%, University 70.6%) | Same training procedure, own data only | |
| Federation boost | **+9.4 points** | 90.0 minus 80.6 | Depends on training setup. An earlier one-shot averaging version gave +3.0 points, so treat the range as about +3 to +9 |
| Pooled ceiling | **92.2%** | Same procedure, all training data in one place | Federation gets most of the way there without sharing emails |
| Phishing flagged by policy | **93.2%** (5 let through) | Share of held-out phishing with score ≥ 0.3, so either quarantined or sent to a human | Includes escalations to humans, not just automatic quarantine |
| Legitimate emails wrongly flagged | **13.1%** | Share of held-out safe emails with score ≥ 0.3 | Analyst workload cost; this is why Approve mode is recommended |
| Autonomy recommendation | **Approve** | Auto mode is recommended only if flag rate ≥ 95% and false flags ≤ 10%. Neither is met | |
| Campaign demo | Shared model **51% → 83%** after one round; University alone 11%, Bank alone 72% | Recall on 180 unseen stock-pump phishing emails from outside the 600 | **Designed scenario.** Overall accuracy 90.0% → 91.7%. False alarms on 211 legitimate stock-related emails rose 4% → 6% |
| Red Team | **7/8** | Policy outcome on 8 hand-written emails | Very small; the miss is the False Positive Trap |
| Disguised phishing | Caught 77% → **64–67%** when disguised. The defence restores **75%** for 4 of 5 disguises; typos stay at 66% | 50% of words disguised in the 73 held-out phishing emails | The defence costs 0.6 points of clean accuracy (89.4%), so the live model doesn't use it |

---

## 7. Honest limitations

- **Small data.** The app uses 600 of the roughly 18,000 available emails, and the test set is 180 emails, so figures move by about 0.6 points per email.
- **Synthetic senders.** The real dataset has no headers, so the model can't use sender reputation, SPF, DKIM or DMARC. The Threat Brief can't measure spoofing.
- **Old emails.** The dataset predates LLM-written phishing, so AI-generated phishing is **not** evaluated.
- **Simulated federation.** All three "organisations" run in one process. There is no network, no secure aggregation, and the noise is not formal differential privacy.
- **Simple model.** A bag-of-words linear model. Typos and paraphrasing can evade it, as the robustness test shows.
- **Recall of 77%.** About a quarter of phishing scores below 0.5. The 0.3 flag threshold catches more, at the cost of 13.1% false flags.
- **Strand 3 prototype.** The warning screens are static mock-ups and were not tested with real users.
- **Strands 2 and 4.** Mostly not addressed.
- **Threat Brief inputs.** Its counts and IOCs come from the labelled dataset, not only from what the model detected. Some IOC domains are mailing-list footers, not malicious sites.

---

## 8. Papers cited and how they inspired the work

These inspired the work. None of them is reproduced.

| Paper | What it says | How ShieldLoop uses it |
|---|---|---|
| **"Evaluation of Federated Learning in Phishing Email Detection"**, *Sensors* 2023 (arXiv:2007.13300) | Federated learning comes close to centralised training with few organisations. It becomes less stable when data is very uneven across organisations. | Supports the federation design and the pooled-ceiling comparison. Cited on the Federation tab. |
| **Kulal et al., "Robust ML-based Detection of Conventional, LLM-Generated, and Adversarial Phishing Emails Using Advanced Text Preprocessing"** (arXiv:2510.11915) | Character-level attacks (DeepWordBug, TextBugger, homoglyph edits) sharply cut detection. Text preprocessing restores much of it. | Inspired the disguised-phishing test and the text-cleaning defence (`robustness.py`). Our own simplified version, not their pipeline. |
| **"Federated Phish Bowl"** (arXiv:2110.06025) | An LSTM with federated learning shares word embeddings across clients with non-IID data, with about 83% accuracy. | Background: shows federated phishing detection on non-IID data is an active research approach. |
| **ChatSpamDetector** (arXiv:2402.18093) | LLM-based phishing detection with explanations. | Background only. ShieldLoop deliberately keeps LLMs out of the decision path, so email text can't change the policy. |
| **NCSC CC4** and NCSC email security guidance | The problem framing and strands. | The banner, the strand mapping and the recommendation references. |

---

## 9. Future work

1. **Real headers and sender reputation.** Use a dataset with headers (Authentication-Results, DKIM-Signature) and add live SPF and DMARC lookups for sender domains (CC4 strand 1 reputation scoring, supporting strand 2).
2. **AI-written phishing test set.** Generate LLM-rewritten phishing under controlled conditions and measure degradation (CC4 strand 5).
3. **Use the full dataset** of about 18,000 emails, run more organisations, and report confidence intervals.
4. **Stronger privacy.** Secure aggregation and formally calibrated differential privacy with clipping, reporting the privacy and accuracy trade-off.
5. **Better model.** Character n-grams or a small transformer for robustness to typos and paraphrasing, while keeping the deterministic policy.
6. **User study** of the warning screens (CC4 strand 3).
7. **Real deployment.** Run each organisation's training on its own server with only updates exchanged over the network.
