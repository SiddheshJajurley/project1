# System Architecture & Sync Design

This document details the sync architecture for our RAG application, outlining the balance between on-device processing and cloud synchronization, and how conflict resolution is handled.

## Sync Architecture Diagram

```mermaid
flowchart TD
    subgraph On-Device["On-Device Environment (Client)"]
        UI[Streamlit UI]
        Cache[(Local SQLite DB)]
        LocalVector[(Local FAISS Index)]
        Classifier[Offline Intent Classifier]
        PersonaDrift[Persona Drift Engine]
        SyncQ[(Local Sync Queue)]
    end

    subgraph Cloud["Cloud Infrastructure (Server)"]
        API[Backend API Gateway]
        MainDB[(Primary Postgres DB)]
        CloudVector[(Global Vector DB)]
        LLM[Gemini LLM API]
    end

    UI --> |1. User Input| Classifier
    Classifier --> |2. Offline Inference| UI
    UI --> |3. Read/Write| Cache
    UI --> |4. RAG Retrieval| LocalVector
    Cache --> |5. Push missing/new data| SyncQ
    SyncQ <--> |6. Bi-directional Sync| API
    API <--> MainDB
    API <--> CloudVector
    UI -.-> |7. Optional Final Generation| LLM
```

## Data Management Strategy

### 1. What Stays Local?
- **Real-time Messages:** Raw chat logs and user messages are immediately stored in the **Local SQLite DB** for zero-latency UI rendering.
- **Intent Classification:** The MLP/Logistic Regression intent classifier runs strictly locally on the CPU (taking < 5ms). It never sends raw text to the cloud for intent tagging.
- **Local FAISS Index:** Checkpoints and topic summaries are embedded using offline TF-IDF/SVD and stored locally in FAISS to ensure search functionality works without internet access.
- **Persona Drift Checkpoints:** Incremental tone scores and triggers are cached locally before batch processing.

### 2. What Syncs to the Cloud?
- **Aggregated Checkpoints:** Instead of syncing every single message (which wastes bandwidth and battery), the system batches 100-message chunks and topic change checkpoints into a **Local Sync Queue**.
- **Global Vector Embeddings:** Once connected to Wi-Fi/Cloud, the local summaries are synced to the Cloud Vector DB (which might use heavier embeddings like sentence-transformers) for deeper semantic search across the entire user base or long-term history.
- **Persona JSON:** The finalized `persona.json` and `persona_drift.json` are synced as user profile metadata.

### 3. Conflict Resolution Strategy

Conflicts primarily occur when a user modifies data across two offline devices simultaneously (e.g., continuing a conversation on a laptop, then separately on a mobile phone before either syncs).

1. **CRDTs for Messaging:** 
   - Messages use a Conflict-Free Replicated Data Type (CRDT) approach. They are assigned a unique combination of `(Device_ID, Local_Timestamp)`. During sync, the Cloud DB deterministically interleaves them, ensuring eventual consistency across all devices.
   
2. **Last-Write-Wins (LWW) for Checkpoints:**
   - If two offline devices independently summarize the same chunk of messages, the Cloud Backend uses Last-Write-Wins based on the `sync_timestamp`.

3. **RAG-Level Conflict Resolution (Information Contradiction):**
   - If retrieved information contradicts itself (e.g., "sister's name is Sarah" from Day 1 vs "sister's name is Emily" from Day 5), the system leverages a **Hybrid Multi-Signal Ranking** algorithm.
   - **Ranking Formula:** `Score = 0.35 × (Similarity) + 0.35 × (Keyword Overlap) + 0.15 × (Recency) + 0.15 × (Emotional Weight)`.
   - The system is designed to prioritize the most recent chronologically sorted checkpoint as the "Ground Truth" while explicitly flagging contradictions (e.g., *"[CONFLICT] Potential contradiction between Day 1 and Day 5 regarding topics involving 'sister'."*). This ensures the user is aware of state drift while always receiving the most current information.
