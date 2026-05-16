# System Design: Offline RAG & Persona Engine

## 1. Architecture Overview

The system is designed as a **fully offline, privacy-first conversational agent**. It operates entirely on the user's device, requiring **no external API calls** after initial installation. All inference, embedding, and retrieval happen locally with CPU-only models under strict latency and size constraints.

### Core Components

| Component | Technology | Size | Latency |
|---|---|---|---|
| Intent Classifier | TF-IDF + Logistic Regression (scikit-learn) | ~180 KB | ~2-5 ms |
| Embedding Engine | TF-IDF + TruncatedSVD (100-dim) | ~1.4 MB | ~1 ms |
| Vector Store | FAISS (IndexFlatL2) | Variable | ~1 ms |
| Sentiment Analysis | VADER (vaderSentiment) | Bundled | ~1 ms |
| Drift Detector | VADER + Keyword Heuristics | No model | ~5 ms |
| UI Layer | Streamlit | — | — |

## 2. On-Device Storage & Models

### Storage Layout

```
project/
├── data/
│   ├── conversations.csv        # Raw input (stays local)
│   ├── checkpoints.json         # Summarized message segments
│   ├── persona.json             # Static persona traits
│   └── persona_drift.json       # Per-day mood/tone timeline
├── models/
│   ├── vectorizer.pkl           # Fitted TF-IDF vectorizer
│   ├── svd.pkl                  # Fitted TruncatedSVD (100-dim)
│   ├── intent_model.pkl         # Trained intent classifier
│   ├── faiss_index.bin          # FAISS vector index
│   └── metadata.pkl             # Checkpoint metadata for retrieval
```

### Embedding Pipeline

- **TF-IDF Vectorizer**: Fitted on the first 200+ messages (8000 features, unigram+bigram)
- **TruncatedSVD**: Reduces to 100 dimensions for FAISS indexing
- **L2 Normalization**: Applied before storage for consistent cosine-like distance

## 3. Sync Architecture (Multi-Device)

The system follows a **"Local-First"** synchronization strategy. The design prioritizes privacy and offline capability while supporting eventual cross-device sync.

### What Stays Local (Never Synced)

| Data | Reason |
|---|---|
| Raw conversation CSV | Privacy — contains raw messages |
| Vector embeddings (FAISS index) | Device-specific, cheap to recompute |
| Intent model weights (`intent_model.pkl`) | Deterministic from training data |
| TF-IDF/SVD models | Derived from local corpus |

### What Syncs Across Devices

| Data | Format | Sync Strategy |
|---|---|---|
| Message Checkpoints | JSON summaries (~5 KB each) | Append-only log |
| Persona Timeline | `persona_drift.json` | LWW per day-key |
| Static Persona | `persona.json` | LWW per user-key |

### Data Conflict Resolution

```
┌─────────────────────────────────────────────┐
│         Conflict Resolution Strategy        │
├─────────────────────────────────────────────┤
│                                             │
│  Persona Traits (persona.json)              │
│  → Last-Write-Wins (LWW)                   │
│  → Keyed by (user, trait_category)          │
│  → Most recent daily update wins            │
│                                             │
│  Daily Mood/Tone (persona_drift.json)       │
│  → LWW per (user, day) key                 │
│  → Timestamp-based resolution              │
│                                             │
│  Message Checkpoints (checkpoints.json)     │
│  → CRDT: Grow-Only Set (G-Set)             │
│  → Each checkpoint has causal ID            │
│  → Append-only, no deletions               │
│  → Duplicate detection via (start_id,       │
│    end_id) pairs                            │
│                                             │
│  RAG Index                                  │
│  → Rebuilt locally after sync               │
│  → Not synced (derived data)               │
│                                             │
└─────────────────────────────────────────────┘
```

**Why LWW + CRDT?**
- **LWW** is ideal for persona data because a user's traits/mood are inherently "latest state wins" — if two devices analyze the same day differently, the most recent analysis is the most correct.
- **CRDT (G-Set)** is ideal for checkpoints because they are append-only: once a segment of conversation is summarized, it never needs to be deleted or modified.

## 4. RAG Conflict Resolution Logic

When multiple retrieved segments provide conflicting information about the same topic:

1. **Recency Ranking**: `Score_recency = 1 / (DaysAgo + 1)` — newer information gets higher weight.
2. **Emotional Significance**: `Score_emotion = |VADER_compound|` — emotionally charged segments are more memorable and relevant.
3. **Combined Score**: `0.6 × Recency + 0.4 × Emotion` — balances freshness with emotional importance.
4. **Contradiction Detection**: If cosine similarity between two retrieved segments is `< 0.5` while they share significant entity overlap (words > 4 chars), a **conflict flag** is raised.
5. **Resolution**: The highest-scored segment is presented as "Latest Information", with contradictions noted as "Potential Shifts" in the response.

## 5. System Diagram

```mermaid
graph TD
    User((User)) -->|Query| Intent[Intent Classifier<br/>TF-IDF + LogReg]
    Intent -->|Intent Label| Router{Route}
    
    Router -->|All intents| Retrieval[RAG Engine]
    Retrieval -->|Encode query| Encoder[TF-IDF + SVD<br/>200-dim]
    Encoder -->|Vector| FAISS[(FAISS Index)]
    FAISS -->|Top-K Chunks| Ranker[Conflict Resolver]
    Ranker -->|Similarity + Recency + Emotion| Scorer[Score & Rank]
    Scorer -->|Contradiction Check| Resolver[Merged Answer]
    Resolver -->|Final Output| UI[Streamlit UI]
    
    CSV[(conversations.csv)] -->|Parse| Checkpoint[Checkpoint Manager]
    Checkpoint -->|Topic Segments| Summary[Extractive Summarizer]
    Summary -->|Summaries| FAISS
    
    Checkpoint -->|All Messages| Drift[Drift Detector<br/>VADER + Keywords]
    Drift -->|Mood/Tone/Day| DriftStore[(persona_drift.json)]
    
    Checkpoint -->|Topic Segments| Persona[Persona Extractor<br/>Pattern Matching]
    Persona -->|Traits| PersonaStore[(persona.json)]
    
    DriftStore -->|Context| UI
    PersonaStore -->|Context| UI
```

## 6. Constraints, Evaluation & Performance

During development, we actively tested Deep Learning embedding models like `sentence-transformers/all-MiniLM-L6-v2`. While powerful, it weighed ~90MB and caused hardware-specific PyTorch dependencies (FFmpeg DLL issues) on Windows. 

To strictly adhere to the offline `<50 MB` size constraint and `<200 ms` execution limit, we engineered a heavily optimized **Classical NLP Pipeline** using Scikit-Learn: `TF-IDF (Word+Char FeatureUnion) + TruncatedSVD (200-dim)`. This approach guarantees ultra-fast CPU performance while fitting the entire intent and semantic search models in under `~20 MB`.

| Constraint | Target | Actual |
|---|---|---|
| Intent model size | < 50 MB | ~180 KB ✅ |
| Retrieval model size | < 50 MB | ~19 MB ✅ |
| Intent inference latency | < 200 ms | ~2-5 ms ✅ |
| External API calls | None | None ✅ |
| Runtime downloads | None | None ✅ |
| CPU-only inference | Required | All scikit-learn ✅ |
