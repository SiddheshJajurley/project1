# User Persona & RAG Chatbot

This project is a complete end-to-end Retrieval-Augmented Generation (RAG) system and Chatbot designed to process a chronological dataset of user conversations, detect topic changes, summarize them, extract multiple user personas, and accurately answer questions based on conversational history.

## Key Features

1. **Chronological RAG System with Checkpoints**
   - **Topic Checkpoints**: The system uses a rolling local embedding (`all-MiniLM-L6-v2`) to detect topic shifts dynamically. If the cosine similarity of a new message compared to the current topic drops below a threshold, a topic checkpoint is triggered.
   - **Customizable Interval Checkpoints**: Independent of topics, the system creates fixed-interval checkpoints. **By default, this is set to every 100 messages**, but it can easily be modified in `main.py`!
   - **Summarization**: When a checkpoint is triggered, the Gemini API (`gemini-flash-latest`) concisely summarizes the text chunk.
   - **Vector Database**: Both Topic Summaries and Raw Message Chunks are stored in a local FAISS index for semantic retrieval.

2. **Persona Extraction for Multiple Users**
   - The system aggregates the generated topic summaries and passes them to a structured extraction prompt.
   - It identifies and structures traits for **both User 1 and User 2**, including:
     - Habits (e.g., late sleeper, food habits)
     - Personal facts (e.g., occupation, events)
     - Personality traits (e.g., funny, serious)
     - Communication style (e.g., tone, emoji usage)
   - This extracted data is saved into a highly structured `persona.json` file.

3. **Streamlit Chatbot UI**
   - A highly-commented, modern web interface.
   - **Sidebar**: Automatically loads `persona.json` and cleanly displays the extracted traits for all users.
   - **Chat Interface**: You can ask questions like "What are User 1's habits?" or "How does User 2 talk?". The chatbot utilizes both the FAISS retrieved context and the Extracted Persona JSON to formulate accurate answers.

---

## 🛠️ Setup & Local Installation

### 1. Prerequisites
- Python 3.10+
- A Google Gemini API Key. Get one for free at [Google AI Studio](https://aistudio.google.com/).

### 2. Install Dependencies
Open your terminal and run the following commands to create a virtual environment and install the required packages:

```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
.\venv\Scripts\Activate.ps1

# (For Mac/Linux use: source venv/bin/activate)

# Install packages
pip install -r requirements.txt
```

### 3. Set up Environment Variables
Create a file named `.env` in the root directory and add your Gemini API Key. The application supports both `GEMINI_API_KEY` and `GOOGLE_API_KEY`:

```env
GOOGLE_API_KEY="your_api_key_here"
```

---

## 🚀 How to Run the Application

### Step 1: Run the Data Processing Pipeline
Before you can chat, you need to process the `conversations.csv` dataset. This pipeline will ingest the CSV, generate the local embeddings, trigger checkpoints, extract the personas, and build the FAISS index.

1. Open `main.py` in your code editor.
2. **(Optional)** You can adjust the number of messages required for an interval checkpoint. Look for this line:
   ```python
   manager = CheckpointManager(sim_threshold=0.3, checkpoint_interval=100)
   ```
   *Change `100` to `50` or any other number to tokenize and checkpoint at different message lengths!*
3. Run the script:
   ```bash
   python main.py
   ```
*(Note: If you have a massive dataset, `main.py` is configured by default to process a slice of the first 1,000 messages to prevent hitting free-tier API rate limits. You can remove `messages = messages[:1000]` in `main.py` if you have a paid tier!)*

### Step 2: Launch the Chatbot
Once the pipeline finishes, you will see `checkpoints.json`, `faiss_index.bin`, and `persona.json` generated in your directory.

Now, boot up the UI:
```bash
streamlit run app.py
```
This will open a new tab in your web browser (usually at `http://localhost:8501`).

---

## ☁️ Deployment (Hosting for Evaluation)
To host this chatbot on the cloud so your evaluators can test it:

1. **Push to GitHub**: Initialize a Git repository in this folder, commit all files (except `venv/`), and push to a public GitHub repository.
2. **Deploy on Streamlit Cloud**:
   - Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
   - Click "New app" and connect your GitHub repository.
   - Set the Main file path to `app.py`.
3. **Configure Secrets**:
   - Before hitting deploy, click **Advanced settings**.
   - Under the "Secrets" field, add your API key:
     ```toml
     GOOGLE_API_KEY="your_api_key_here"
     ```
4. **Deploy**: Click Deploy! Streamlit Cloud will automatically install `requirements.txt` and host your chatbot at a public URL.
