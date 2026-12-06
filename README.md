# AegisLocal SOC v2.0 — Offline AI Phishing Detection, Header Forensics & SOC Triage

A **100% offline, locally runnable** AI Phishing Detection and Security Operations Center (SOC) Triage platform built with Python, scikit-learn, local Ollama, SQLite, and a dark executive Streamlit UI.

Designed for security teams and privacy-conscious organizations that need rapid phishing triage, raw `.eml` header forensics, LGPD/GDPR PII redaction, and analyst-in-the-loop quality tracking **without ever sending sensitive corporate emails or PII to external cloud APIs**.

---

## What's New in v2.0

- **`.eml` Email File Upload & Header Forensics (`engine/eml_parser.py`)**: Upload raw `.eml` messages alongside standard text/URL input. Parses `From`, `Reply-To`, `Return-Path`, and `Authentication-Results` / `Received-SPF` headers strictly in volatile memory to detect sender spoofing mismatches and `SPF / DKIM / DMARC` failures, feeding those signals directly into `risk_scorer.py`. Includes a ready-to-test sample file at `data/sample_phishing_microsoft_spoof.eml`.
- **PII / LGPD Masking Layer before LLM Inference (`engine/pii_masker.py`)**: Automatically redacts sensitive PII (email addresses, Brazilian CPFs, CNPJs, API keys/tokens/JWTs, and IPv4 addresses) into `[REDACTED_*]` placeholders before building local Ollama prompts, displaying a live **LGPD PII Guard** badge with redacted item counts.
- **Human-in-the-Loop Analyst Feedback & Model Precision KPI**: Analysts can click **Confirm Verdict** or **Flag False Positive** after every scan. Feedback is stored in local SQLite (`audit_logs.db`) and tracked via a live **Model Precision (Analyst Feedback)** KPI in the Executive SOC Analytics tab.
- **One-Click Incident Report & Audit Exports (`engine/report_exporter.py`)**: Download structured `.md` SOC incident triage tickets (dynamically rendered in the active EN or PT-BR language with defanged URLs and header forensics) and export the strictly anonymized audit log as `.csv`.

---

## Key Capabilities

- **Zero External Cloud Dependencies**: Runs strictly on `localhost` with zero third-party cloud LLM APIs, external font CDNs, or telemetry calls.
- **Hybrid Detection Engine**: Combines deterministic URL/linguistic heuristics, `.eml` RFC header forensics, and a locally trained TF-IDF + Random Forest NLP model (`scikit-learn`) with calibrated SOC risk scoring (`0–100`).
- **Local GenAI SOC Copilot (Ollama)**: Streams executive verdicts and user action plans from local Ollama (`http://localhost:11434`, default `llama3.2`) with a live `Online / Offline` status badge, dynamic local model selector, mandatory LGPD PII masking, and **automatic graceful fallback** to deterministic rule-based playbooks when Ollama is offline.
- **Privacy-by-Design Auditing (LGPD / GDPR)**: Logs strictly anonymized scan telemetry and analyst verdicts to local SQLite (`data/audit_logs.db`)—raw email bodies, headers, subjects, senders, and raw URLs are **never written to disk**.
- **Full Bilingual Support (EN / PT-BR)**: Instant sidebar switching between English and Brazilian Portuguese (`locales/en.json`, `locales/pt.json`), dynamically translating UI labels, risk explanations, SOC recommendations, analytics charts, incident ticket exports, and demo presets.
- **Executive SOC Analytics Dashboard**: Live SQLite-backed KPIs (total scans, high/critical detection rate, average risk score, local LLM utilization, and **Model Precision from Analyst Feedback**), Top Threat Vectors chart, Severity Distribution chart, anonymized audit log table, and one-click `.csv` export.

---

## Hybrid Architecture (v2.0)

```mermaid
flowchart LR
    UI["Dark Executive Streamlit UI (EN / PT-BR)"] --> EML["EML Header Forensics\n(From / Reply-To / Return-Path / SPF-DKIM-DMARC)"]
    UI --> FE["Heuristic Feature Extractor\n(URLs, Raw IPs, Shorteners, Typosquatting, NLP Rules)"]
    UI --> ML["Local ML Classifier\n(TF-IDF + Random Forest / joblib)"]
    EML --> SC["Hybrid Risk Scorer\n(0–100 Score & Severity Tier)"]
    FE --> SC
    ML --> SC
    SC --> PII["PII / LGPD Masking Layer\n([REDACTED_EMAIL/CPF/CNPJ/API_KEY/IPV4])"]
    PII --> OLL["Local Ollama Copilot\n(localhost:11434 • llama3.2 Streaming)"]
    OLL -- "Offline / Unavailable" --> FB["Rule-Based SOC Playbook Fallback"]
    SC --> DB[("SQLite Audit DB\n(Anonymized Telemetry & Analyst Feedback)")]
    OLL --> EXP["Incident Ticket (.md) & Audit (.csv) Exporter"]
    FB --> EXP
    UI -- "Confirm / False Positive" --> DB
    DB --> AN["Executive SOC Analytics Tab\n(Model Precision KPI & Charts)"]
```

### Detection & Privacy Layers

1. **EML Header Forensics (`engine/eml_parser.py`)**
   - Uses Python's standard library `email` package (zero external network calls or DNS queries).
   - Extracts `From`, `Reply-To`, `Return-Path`, `Subject`, plain/HTML body text (preserving hyperlink URLs), and `Authentication-Results` / `Received-SPF` headers.
   - Detects domain spoofing mismatches (`From ≠ Reply-To`, `From ≠ Return-Path`) while allowing aligned subdomains, plus `SPF / DKIM / DMARC` failures, generating `header_spoofing` and `email_auth_failure` threat vectors.

2. **Heuristic Feature Extractor (`engine/feature_extractor.py`)**
   - Extracts and defangs URLs (`hxxp://`, `[.]`) for safe analyst review.
   - Detects raw IPv4/IPv6 addresses in URLs, public URL shorteners (`bit.ly`, `tinyurl.com`, `rb.gy`, `cutt.ly`, etc.), IDN punycode (`xn--`), and high-risk TLDs.
   - Detects **typosquatting & brand combosquatting** via homoglyph normalization (`0→o`, `1→l`, `rn→m`, `vv→w`) and `SequenceMatcher` similarity against major global and Brazilian domains (`microsoft.com`, `google.com`, `linkedin.com`, `github.com`, `aws.amazon.com`, `gov.br`, `itau.com.br`, `nubank.com.br`, and more) while exempting genuine official subdomains.
   - Identifies bilingual (EN + PT-BR) urgency/coercion triggers, credential/MFA harvesting lures, and financial/BEC solicitation patterns (with negation awareness so legitimate IT advisories like *"IT will never ask for your password"* do not false-positive).

3. **Local NLP Classifier (`engine/ml_classifier.py`)**
   - Trains a `TfidfVectorizer` (1–2 n-grams) + `RandomForestClassifier` pipeline on a built-in bilingual synthetic corporate dataset and persists it locally to `data/phishing_model.joblib`.
   - Works out-of-the-box on first run—no external datasets or downloads required.

4. **Hybrid Risk Scorer (`engine/risk_scorer.py`)**
   - Fuses heuristic weights, `.eml` header forensic vectors, and ML phishing probability with SOC correlation overrides into a `0–100` score and severity tier (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).

5. **PII / LGPD Masking Layer (`engine/pii_masker.py`)**
   - Masks email addresses (`[REDACTED_EMAIL]`), Brazilian CPFs (`[REDACTED_CPF]`), CNPJs (`[REDACTED_CNPJ]`), API keys/JWTs/tokens (`[REDACTED_API_KEY]`), and IPv4 addresses (`[REDACTED_IPV4]`) strictly prior to local LLM inference.

6. **Local Ollama Copilot (`engine/ollama_copilot.py`)**
   - Connects strictly to `http://localhost:11434` (`/api/tags` and `/api/chat` with streaming) using LGPD-masked excerpts.
   - Automatically switches to a structured, localized rule-based SOC verdict and remediation plan if Ollama is not running or the selected model is not pulled.

---

## Privacy by Design (LGPD / GDPR)

Raw message inputs and uploaded `.eml` files exist **only in volatile memory** during active analysis and are discarded immediately afterward. The local SQLite database (`data/audit_logs.db`) stores strictly anonymized metadata across two normalized tables:

### `scan_audit_logs`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER` | Auto-incrementing scan identifier |
| `timestamp` | `TEXT` | UTC ISO-style timestamp |
| `language` | `TEXT` | UI language used (`en` or `pt`) |
| `risk_score` | `INTEGER` | Calibrated hybrid risk score (`0–100`) |
| `classification` | `TEXT` | Severity tier (`low`, `medium`, `high`, `critical`) |
| `url_count` | `INTEGER` | Count of extracted URLs (raw URLs are not stored) |
| `triggered_vectors` | `TEXT` | JSON array of canonical threat vector codes |
| `used_llm` | `INTEGER` | `1` if local Ollama generated the verdict, `0` if rule-based fallback |

### `analyst_feedback`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER` | Auto-incrementing feedback record identifier |
| `scan_id` | `INTEGER` | Unique foreign key referencing `scan_audit_logs(id)` |
| `feedback` | `TEXT` | Analyst verdict (`confirmed` or `false_positive`) |
| `timestamp` | `TEXT` | UTC timestamp when analyst feedback was recorded |

---

## Local Setup & Execution

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.12)
- *(Optional)* [Ollama](https://ollama.com/) installed locally for LLM-assisted SOC narratives

### 2. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd local-ai-phishing-detector

# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Optional: Configure Local Ollama

To enable live streaming AI SOC narratives (the app works completely offline without this via automatic rule-based fallback):

```bash
# Start Ollama locally (if not already running as a service)
ollama serve

# Pull the default model
ollama pull llama3.2
```

Verify Ollama is reachable on `http://localhost:11434`; the sidebar status badge will automatically show **ONLINE • localhost:11434** and populate your installed local models.

### 4. Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. You can test immediately using:
- **Quick Demo Presets** (2 realistic phishing attacks and 2 legitimate corporate emails in both EN and PT-BR), or
- **Upload Raw `.eml` File** using the included sample at `data/sample_phishing_microsoft_spoof.eml` to demonstrate header spoofing forensics, SPF/DKIM/DMARC failures, LGPD PII masking, analyst feedback, and `.md` / `.csv` exports.

### 5. Run Automated Tests

```bash
pytest -v
```

---

## Project Structure

```text
local-ai-phishing-detector/
├── app.py                                      # Dark executive Streamlit UI v2.0 (Triage Scanner & SOC Analytics)
├── requirements.txt                            # Offline Python dependencies
├── pytest.ini                                  # Pytest configuration
├── README.md                                   # Project documentation
├── .streamlit/
│   └── config.toml                             # Dark executive SOC Streamlit theme & offline config
├── locales/
│   ├── en.json                                 # English UI strings, threat explanations, SOC playbooks, reports
│   └── pt.json                                 # Brazilian Portuguese (PT-BR) translations
├── engine/
│   ├── __init__.py
│   ├── eml_parser.py                           # Offline .eml parser & RFC header forensics (SPF/DKIM/DMARC, spoofing)
│   ├── pii_masker.py                           # LGPD PII masking layer (emails, CPFs, CNPJs, API keys, IPv4s)
│   ├── feature_extractor.py                    # URL, IP, shortener, typosquatting, urgency & credential rules
│   ├── ml_classifier.py                        # Local TF-IDF + Random Forest NLP classifier (joblib)
│   ├── risk_scorer.py                          # Hybrid risk fusion (heuristics + header forensics + ML)
│   ├── ollama_copilot.py                       # Local Ollama streaming client (PII-masked) + rule-based fallback
│   ├── audit_logger.py                         # Privacy-first SQLite audit logger, analyst feedback & KPI queries
│   └── report_exporter.py                      # Bilingual .md incident ticket & anonymized .csv exporters
├── data/
│   ├── sample_emails.json                      # 4 bilingual demo presets (2 phishing, 2 legitimate)
│   ├── sample_phishing_microsoft_spoof.eml     # Sample raw .eml phishing file for header forensics & PII testing
│   ├── audit_logs.db                           # Auto-generated local SQLite database (gitignored)
│   └── phishing_model.joblib                   # Auto-generated local ML artifact (gitignored)
└── tests/
    ├── test_engine.py                          # Core engine tests (heuristics, ML, fallback, privacy schema)
    ├── test_v2_features.py                     # v2.0 tests (.eml parser, PII masker, feedback KPI, .md/.csv exports)
    └── test_ui.py                              # End-to-end Streamlit AppTest UI & feedback smoke tests
```
