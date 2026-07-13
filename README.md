# VittMitra AI 💰
### AI Agent for Digital Financial Literacy
**Problem Statement No. 7 — IBM watsonx.ai Hackathon**

---

> *VittMitra* (Hindi: वित्तमित्र) means **"Financial Friend"** — a multilingual, RAG-powered financial literacy assistant that empowers everyday Indians, protects them from fraud, and builds confidence in navigating digital finance.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 🤖 **IBM Granite LLM** | `granite-13b-instruct-v2` via watsonx.ai — instruction-following, factual, safe |
| 📚 **RAG Knowledge Base** | FAISS vector store over 5 curated financial literacy documents |
| 🌐 **10 Languages** | English, Hindi, Tamil, Telugu, Bengali, Marathi, Kannada, Gujarati, Malayalam, Odia |
| 🛡️ **Safety Guardrails** | System prompt hard-codes refusal of OTPs, PINs, sensitive data; scam alerts |
| 💬 **Modern Chat UI** | Streamlit chat interface with session state, sidebar controls, quick starters |
| 🔒 **Strict SoC** | `app.py` = UI only · `agent.py` = LLM/RAG only · `config.py` = settings only |

---

## 🗂️ Project Structure

```
VittMitra/
│
├── app.py                  # Streamlit frontend (UI only — NO AI code)
├── agent.py                # Core AI backend (LangChain RAG + IBM Granite)
├── ingest.py               # One-time data ingestion script
├── config.py               # Central configuration (env vars, constants)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
│
├── data/                   # Financial literacy source documents
│   ├── upi_guide.txt           # UPI usage, setup, limits, safety
│   ├── scam_prevention.txt     # 8 scam types + reporting steps
│   ├── interest_rates_loans.txt# SI/CI/EMI formulas, CIBIL, FD/RD
│   ├── personal_budgeting.txt  # 50-30-20 rule, SIP, insurance
│   └── government_schemes.txt  # Jan Dhan, PMJJBY, APY, Mudra Loan
│
└── vector_store/           # Auto-created by ingest.py (FAISS index)
    ├── index.faiss
    └── index.pkl
```

---

## 🚀 Quick Setup Guide

### Prerequisites
- Python 3.10 or 3.11
- An [IBM Cloud Lite account](https://cloud.ibm.com/registration) (free)
- An IBM watsonx.ai project with **IBM Granite** model access

### Step 1 — Clone and Install Dependencies

```bash
git clone https://github.com/your-username/vittmitra-ai.git
cd vittmitra-ai

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/macOS
venv\Scripts\activate             # Windows

# Install all dependencies
pip install -r requirements.txt
```

### Step 2 — Configure IBM watsonx.ai Credentials

```bash
# Copy the template
cp .env.example .env
```

Edit `.env` and fill in:

```env
WATSONX_API_KEY=your_ibm_cloud_api_key
WATSONX_PROJECT_ID=your_watsonx_project_id
WATSONX_URL=https://us-south.ml.cloud.ibm.com
GRANITE_MODEL_ID=ibm/granite-13b-instruct-v2
```

**Where to find these:**
- `WATSONX_API_KEY`: [IBM Cloud → Manage → API Keys](https://cloud.ibm.com/iam/apikeys)
- `WATSONX_PROJECT_ID`: watsonx.ai → Your Project → Manage → General → **Project ID**
- `WATSONX_URL`: Your IBM Cloud region endpoint (default: `us-south`)

### Step 3 — Build the Knowledge Base

```bash
python ingest.py
```

This will:
1. Load all 5 financial literacy documents from `data/`
2. Split them into ~800-character overlapping chunks
3. Download and run `all-MiniLM-L6-v2` embedding model locally (~90 MB, one-time)
4. Save the FAISS index to `vector_store/`

**Expected output:**
```
2024-01-01 10:00:00 [INFO] VittMitra AI — Document Ingestion Pipeline Starting
2024-01-01 10:00:01 [INFO] Found 5 .txt file(s). Loading...
2024-01-01 10:00:02 [INFO] Document splitting complete: 5 doc(s) → 89 chunk(s)
2024-01-01 10:00:15 [INFO] Embedding complete in 12.3s.
2024-01-01 10:00:15 [INFO] FAISS index saved to: ./vector_store
2024-01-01 10:00:15 [INFO] ✅ Ingestion complete! You can now start the Streamlit app.
```

### Step 4 — Launch the App

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` 🎉

---

## 🏗️ Architecture Deep Dive

```
┌─────────────────────────────────────────────────────────────────────┐
│                        STREAMLIT FRONTEND (app.py)                  │
│  ┌──────────────┐  ┌──────────────────────────────────────────────┐ │
│  │   Sidebar    │  │           Chat Interface                     │ │
│  │ • Lang select│  │  st.chat_message (user) + st.chat_input      │ │
│  │ • Show srcs  │  │  Session state: messages[], total_queries    │ │
│  │ • Quick Qs   │  │  Safety banner + welcome message             │ │
│  └──────────────┘  └──────────────────────────────────────────────┘ │
│          │                          │                                │
│          └────────────── ①User Input (any language)                 │
│                                     │                                │
│                    ② deep-translator (→ English)                     │
│                                     │                                │
└─────────────────────────────────────┼───────────────────────────────┘
                                      │  get_agent_response(EN query)
                         ─────────────▼──────────────────────
┌────────────────────────────────────────────────────────────────────┐
│                      AI BACKEND (agent.py)                         │
│                                                                    │
│  ┌──────────────┐    ③ Similarity    ┌──────────────────────────┐  │
│  │  User Query  │ ──── Search ─────► │  FAISS Vector Store      │  │
│  │  (English)   │                    │  (all-MiniLM-L6-v2 vecs) │  │
│  └──────────────┘                    └──────────────┬───────────┘  │
│                                                     │ top-k chunks │
│  ┌──────────────────────────────────────────────────▼───────────┐  │
│  │                    PromptTemplate                             │  │
│  │  VITTMITRA_SYSTEM_PROMPT                                      │  │
│  │  + {context} (retrieved chunks) + {question}                 │  │
│  └──────────────────────────────────────────────┬───────────────┘  │
│                                                 │                   │
│                                   ④ IBM watsonx.ai API              │
│                          ┌──────────────────────▼────────────────┐ │
│                          │  IBM Granite 13B Instruct v2           │ │
│                          │  (WatsonxLLM via langchain_ibm)        │ │
│                          └──────────────────────┬────────────────┘ │
│                                                 │ English answer    │
└─────────────────────────────────────────────────┼──────────────────┘
                                                  │
                         ─────────────────────────▼──────────────────
┌───────────────────────────────────────────────────────────────────┐
│                    BACK IN app.py                                  │
│  ⑤ deep-translator (English → User's selected language)           │
│  ⑥ st.chat_message("assistant") renders final answer              │
│  ⑦ Source document badges displayed (if enabled)                  │
└───────────────────────────────────────────────────────────────────┘
```

---

## 🧠 IBM Granite Model Configuration

| Parameter | Value | Reason |
|---|---|---|
| `model_id` | `ibm/granite-13b-instruct-v2` | Best instruction following in IBM portfolio |
| `decoding_method` | `greedy` | Deterministic, factual outputs (no hallucination variability) |
| `max_new_tokens` | `800` | Sufficient for detailed explanations within context window |
| `temperature` | `0.3` | Low → factual and consistent; not too rigid |
| `repetition_penalty` | `1.10` | Prevents repetitive safety disclaimers |

---

## 📚 Knowledge Base Topics

| Document | Topics Covered |
|---|---|
| `upi_guide.txt` | UPI setup, sending/receiving, limits, error codes, complaints |
| `scam_prevention.txt` | 8 scam types (OTP, fake QR, screen-share, KYC fraud...), reporting |
| `interest_rates_loans.txt` | SI/CI formulas, EMI calculation, credit score, FD/RD |
| `personal_budgeting.txt` | 50-30-20 rule, emergency fund, SIP, insurance, debt strategies |
| `government_schemes.txt` | Jan Dhan, DBT, AEPS, NPS, APY, PMJJBY, PMSBY, Mudra Loan |

To add more knowledge: drop `.txt` or `.pdf` files into `data/` and re-run `python ingest.py`.

---

## 🌐 Supported Languages

English · हिन्दी · தமிழ் · తెలుగు · বাংলা · मराठी · ಕನ್ನಡ · ગુજરાતી · മലയാളം · ଓଡ଼ିଆ

Translation is powered by `deep-translator` (GoogleTranslator) — free, no API key required.

---

## 🛡️ Safety Guardrails (System Prompt)

The IBM Granite model is instructed via the system prompt to:
- **NEVER** process or acknowledge OTPs, PINs, CVVs, passwords, or account numbers
- **IMMEDIATELY** alert users who describe active scam scenarios with emergency steps
- **REFUSE** to recommend unregulated financial products or high-risk investments
- **REDIRECT** non-financial questions to appropriate professionals
- **STAY GROUNDED** in the retrieved context and acknowledge knowledge limits honestly

---

## ⚠️ Important Notes

1. **Do not commit `.env`** — it contains your IBM Cloud API key
2. **`vector_store/` can be regenerated** from `data/` at any time via `ingest.py`
3. **Translation quality**: Deep-translator uses Google Translate under the hood; quality is excellent for Indian languages
4. **Rate limits**: IBM Cloud Lite tier has token-per-minute limits; add retry logic for production
5. **Custom PDFs**: Drop any `.pdf` file into `data/` and re-run `ingest.py` — it's automatically included

---

## 📞 Emergency Contacts (Built into the App)

| Resource | Contact |
|---|---|
| Cyber Crime Helpline | **1930** |
| Cyber Crime Portal | [cybercrime.gov.in](https://cybercrime.gov.in) |
| NPCI UPI Helpline | 1800-120-1740 |
| RBI Banking Ombudsman | [rbi.org.in](https://www.rbi.org.in) |

---

## 📄 License

MIT License — Built for IBM watsonx.ai Hackathon, Problem Statement No. 7.
