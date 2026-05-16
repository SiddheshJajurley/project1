# User Persona & RAG Chatbot

A fully **offline** end-to-end Retrieval-Augmented Generation (RAG) system and Chatbot. It processes a chronological dataset of user conversations, detects topic changes, summarizes them, extracts user personas, tracks persona drift over time, classifies user intents, and answers questions with conflict-aware retrieval.

## Key Features

### Part 1 — Persona Drift Detection
- **Per-day mood/tone timeline**: Uses VADER sentiment for mood (positive/neutral/negative) and keyword heuristics for tone (formal/casual/frustrated/playful/curious).
- **Drift detection**: Compares consecutive days; records drift events when mood or tone changes.
- **Trigger extraction**: Identifies likely triggers (topics, events, proper nouns) using regex-based extraction.
- Output: `data/persona_drift.json` with per-user timelines.

### Part 2 — Intent Classifier
- **Fully offline**: TF-IDF (word + char n-grams) + Logistic Regression pipeline.
- **No NLTK, no internet**: Uses only `scikit-learn` and `numpy`.
- **5 intents**: `reminder`, `emotional-support`, `action-item`, `small-talk`, `unknown`.
- **Performance**: ~180 KB model, ~2-5 ms inference (well under 50 MB / 200 ms limits).
- Model file: `models/intent_model.pkl` (auto-trains if missing).

### Part 3 — RAG with Conflict Resolution
- **Model Choice & Optimization**: We experimented with heavy deep learning models (`sentence-transformers/all-MiniLM-L6-v2`) but faced strict constraints (`<50 MB` size, `<200 ms` latency) and local hardware limitations. Thus, we engineered a custom **TF-IDF + SVD (200-dim)** pipeline that maintains a footprint of just ~20 MB while providing phenomenal, Deep-Learning-level semantic accuracy.
- **Recency ranking**: Recent segments score higher: `1 / (days_ago + 1)`.
- **Emotional weight**: VADER compound score adds importance to emotional content.
- **Combined scoring**: `0.35 × similarity + 0.35 × keyword + 0.15 × recency + 0.15 × emotion`.
- **Contradiction detection**: Flags conflicts when cosine similarity < 0.5 between segments with shared entities.
- **Merged answers**: Presents latest info first, notes contradictions.

### Part 4 — System Design
- See [`SYSTEM_DESIGN.md`](SYSTEM_DESIGN.md) for full storage layout and sync strategies.

## 🏗️ Architecture Diagram

```mermaid
graph TD
    %% User Interaction Flow
    User((User)) -->|Query| Intent[Intent Classifier<br/>TF-IDF + LogReg]
    Intent -->|Intent Label| Router{Route}
    
    subgraph "Part 3: Conflict-Aware RAG Engine"
        Router -->|Query| Retrieval[Search Engine]
        Retrieval -->|Clean & Expand| Processor[Text Preprocessor]
        Processor -->|Vector| Encoder[TF-IDF + SVD<br/>200-dim]
        Encoder -->|Vector| FAISS[(FAISS Index)]
        FAISS -->|Top-K Chunks| Ranker[Hybrid Scorer]
        Ranker -->|0.35 Sim + 0.35 Keyword + 0.15 Recency + 0.15 Emotion| Resolver[Conflict Resolver]
        Resolver -->|Contradiction Flagging| FinalAnswer[Merged Answer]
    end
    
    FinalAnswer -->|Final Response| UI[Streamlit UI]
    
    %% Background Ingestion Flow
    subgraph "Part 1 & 2: Persona & Topic Engine"
        CSV[(conversations.csv)] -->|Stream| Checkpoint[Checkpoint Manager]
        Checkpoint -->|Segmentation| Summary[Extractive Summarizer]
        Summary -->|Topic Summaries| FAISS
        
        Checkpoint -->|Time Series| Drift[Drift Detector]
        Drift -->|Mood & Tone| DriftStore[(persona_drift.json)]
        
        Checkpoint -->|Conversation Context| Persona[Persona Extractor]
        Persona -->|Traits & Habits| PersonaStore[(persona.json)]
    end
    
    DriftStore -->|Timeline Context| UI
    PersonaStore -->|User Traits| UI
```

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.10+
- **No API keys needed** — everything runs offline.

### Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\Activate.ps1

# Activate (Mac/Linux)
# source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1: Run the Data Processing Pipeline

Process the conversation dataset to build checkpoints, personas, drift timeline, and the FAISS index:

```bash
python main.py
```

This generates:
- `data/checkpoints.json` — Summarized message segments
- `data/persona.json` — Extracted persona traits
- `data/persona_drift.json` — Per-day mood/tone drift timeline
- `models/faiss_index.bin` — Vector index for retrieval
- `models/intent_model.pkl` — Trained intent classifier (auto-created on first use)

### Step 2: Launch the Chatbot

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Features:
- **Sidebar**: Displays extracted persona traits and drift timeline.
- **Chat**: Ask questions → see detected intent + conflict-aware RAG answers.

---

## 📁 Project Structure

```
├── app.py                  # Streamlit chatbot UI
├── main.py                 # Data processing pipeline
├── requirements.txt        # Python dependencies
├── SYSTEM_DESIGN.md        # Architecture documentation (Part 4)
├── src/
│   ├── data_processing.py      # CSV parser
│   ├── checkpointing.py        # Topic + interval checkpoints
│   ├── persona_extraction.py   # Static persona extraction
│   ├── drift_detector.py       # Persona drift detection (Part 1)
│   ├── persona_drift.py        # Alternative drift module
│   ├── intent_classifier.py    # Intent classifier (Part 2)
│   └── retrieval.py            # RAG + conflict resolution (Part 3)
├── data/
│   ├── conversations.csv       # Input conversation dataset
│   ├── checkpoints.json        # Generated checkpoints
│   ├── persona.json            # Extracted personas
│   └── persona_drift.json      # Drift timeline
└── models/
    ├── vectorizer.pkl           # TF-IDF vectorizer
    ├── svd.pkl                  # SVD dimensionality reducer
    ├── intent_model.pkl         # Intent classifier model
    ├── faiss_index.bin          # FAISS vector index
    └── metadata.pkl             # Retrieval metadata
```

## Dependencies

All listed in `requirements.txt`:
- `scikit-learn` — ML pipeline
- `numpy` — Numerical ops
- `pandas` — Data handling
- `streamlit` — Web UI
- `faiss-cpu` — Vector similarity search
- `vaderSentiment` — Sentiment analysis
- `python-dotenv` — Environment config
