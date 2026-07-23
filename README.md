# TPDDL Non-Technical Loss Detection Portal

> **Tata Power Delhi Distribution Ltd.** · Electricity Theft & Meter Tampering Detection  
> Production-grade FastAPI & AI Command Portal that transforms raw smart meter signals into a prioritized enforcement hit-list.

---

## ⚡ Business Context & Operational Objectives

Non-Technical Losses (NTL) — electricity theft, meter tampering, and billing fraud — represent one of the largest controllable operational costs for power distribution utilities. Manual field inspections are expensive (₹1,500–₹5,000 per raid) and inefficient when unguided by predictive intelligence.

This portal delivers high-precision targeted enforcement:

| Problem | Operational Solution |
|---|---|
| Too many false-positive raids ("dry rolls") | Precision-first threshold calibration satisfying a 65%+ audit precision floor |
| Noisy recorded theft labels | Model evaluated against physical field audit ground truth |
| Unranked suspect lists | Real-time, probability-ranked enforcement hit-list with High / Medium / Low risk tiers |
| Unaudited operations | Automated cloud audit logging via Supabase DB for all login and inference events |

---

## 📊 Key Operational Metrics

| Metric | Value | Notes |
|---|---|---|
| **Test Precision** | 73.4% | Exceeds the 65% business floor |
| **Test Recall** | 97.2% | Near-complete coverage of real theft |
| **PR-AUC** | 0.9696 | Area under Precision-Recall curve |
| **Optimal Threshold** | 0.6725 | Calibrated on audit ground truth |
| **Dataset** | 10,000 consumers | 12 meter-signal features |
| **Recorded theft rate** | 8.3% | Operational noisy labels |
| **Audit ground truth rate** | 3.6% | Physical field verification |

---

## 🛠️ Technology Stack

| Layer | Architecture |
|---|---|
| **Backend API** | FastAPI (Python 3.9+) & Uvicorn ASGI Server |
| **Frontend UI** | HTML5, Modern CSS Design System (Glassmorphism, Bento Cards, Responsive Command Rail) |
| **Interactions & Viz** | Vanilla JavaScript (ES6+), Plotly.js (interactive evaluation charts) |
| **Database & Audit** | Supabase Cloud DB (PostgreSQL) with SQLite fallback |
| **ML Core** | scikit-learn (Logistic Regression L2), skops (safe serialization), joblib |
| **MLOps & Tracking** | MLflow (15 benchmarked model runs in SQLite tracking store) |

---

## 📂 Project Structure

```
ntl_detection/
├── src/
│   ├── api/
│   │   ├── app.py                ← FastAPI application entry point & static file server
│   │   ├── routes.py             ← API endpoints (auth, overview, EDA, model intel, inference)
│   │   ├── services.py           ← ML inference engines, threshold calibrator & CAPTCHA logic
│   │   └── supabase_client.py    ← Supabase Cloud DB integration & audit logger
│   └── static/
│       ├── index.html            ← Mission Control Single Page Application (SPA)
│       ├── style.css             ← Enterprise CSS design system & micro-animations
│       └── app.js                ← SPA state manager, Plotly chart orchestrator & UI logic
├── models/
│   ├── logistic_regression.skops ← Production model binary (skops safe format)
│   ├── feature_scaler.joblib     ← StandardScaler fitted on training data
│   └── threshold.json            ← Calibrated optimal threshold
├── data/
│   └── raw/                      ← Source CSV datasets
├── Procfile                      ← Cloud deployment configuration (Render / Railway / Heroku)
├── .env.example                  ← Environment variables template for Supabase DB
├── requirements.txt              ← Production Python dependencies
├── .gitignore                    ← Git ignore rules
└── README.md
```

---

## 🚀 Local Quickstart Guide

### 1. Clone & Setup Environment

```bash
# Clone repository
git clone https://github.com/your-org/tpddl-ntl-detection.git
cd tpddl-ntl-detection

# Create & activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Secrets (Optional Supabase DB)

Create a `.env` file in the root directory (or copy from `.env.example`):

```env
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-supabase-anon-key
```

*(If `.env` is omitted, the application seamlessly uses a local SQLite fallback database for logging).*

### 3. Launch the Server

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Open **`http://localhost:8000`** in your browser.
<!-- 
---

## 🔐 Authorized Demo Credentials

| Email Address | Password | Role |
|---|---|---|
| `officer@tatapower-ddl.com` | `officer123` | NTL Enforcement Lead |
| `admin@tatapower-ddl.com` | `admin123` | System Administrator |
| `analyst@tatapower-ddl.com` | `password` | Data Analyst |
| `demo@tatapower-ddl.com` | `demo123` | Field Inspector | -->

<!-- ---

## ☁️ Deployment Instructions -->
<!-- 
### Deploying to Render / Railway / Heroku

1. Push your code to your GitHub repository.
2. Connect your repository to **Render** or **Railway**.
3. Set the **Build Command**:
   ```bash
   pip install -r requirements.txt
   ```
4. Set the **Start Command**:
   ```bash
   uvicorn src.api.app:app --host 0.0.0.0 --port $PORT
   ```
5. Add `SUPABASE_URL` and `SUPABASE_KEY` under Environment Variables in your hosting dashboard. -->
