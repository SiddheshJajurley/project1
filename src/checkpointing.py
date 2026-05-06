import os
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
else:
    print("Warning: GEMINI_API_KEY not found in environment. Summarization may fail.")

class CheckpointManager:
    def __init__(self, sim_threshold=0.3, rolling_window=5, checkpoint_interval=100):
        # Load local lightweight embedding model
        print("Loading local embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.sim_threshold = sim_threshold
        
        # Generative model for summarization
        self.llm = genai.GenerativeModel('gemini-flash-latest')
        
        # State
        self.checkpoint_interval = checkpoint_interval
        self.current_topic_messages = []
        self.rolling_window = rolling_window
        self.current_topic_embedding = None
        
        self.all_messages = []
        
        # Outputs
        self.topic_checkpoints = []
        self.msg_100_checkpoints = []
        
    def _cosine_sim(self, v1, v2):
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)
        if v1_norm == 0 or v2_norm == 0:
            return 0.0
        return np.dot(v1, v2) / (v1_norm * v2_norm)

    def _update_topic_embedding(self, new_emb):
        if self.current_topic_embedding is None:
            self.current_topic_embedding = new_emb
        else:
            # We can use an exponential moving average or simple average of the last N
            alpha = 0.5
            self.current_topic_embedding = alpha * new_emb + (1 - alpha) * self.current_topic_embedding
            # Normalize
            self.current_topic_embedding /= np.linalg.norm(self.current_topic_embedding)

    def _summarize_chunk(self, messages: List[Dict]) -> str:
        if not messages:
            return ""
        
        text_chunk = "\n".join([f"{m['speaker']}: {m['text']}" for m in messages])
        prompt = (
            "Summarize the following conversation segment concisely. "
            "Focus on the main topic discussed and any key information revealed.\n\n"
            f"{text_chunk}"
        )
        try:
            response = self.llm.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"Error during summarization: {e}")
            return "Summary unavailable due to error."

    def process_message(self, message: Dict):
        self.all_messages.append(message)
        text = f"{message['speaker']}: {message['text']}"
        emb = self.embedding_model.encode(text)
        message['embedding'] = emb # store for later retrieval if needed
        
        is_topic_change = False
        
        if self.current_topic_embedding is not None and len(self.current_topic_messages) >= 2:
            sim = self._cosine_sim(emb, self.current_topic_embedding)
            if sim < self.sim_threshold:
                is_topic_change = True
        
        if is_topic_change:
            # Create topic checkpoint
            summary = self._summarize_chunk(self.current_topic_messages)
            
            # Use mean embedding of the segment for retrieval later
            segment_embs = [m['embedding'] for m in self.current_topic_messages]
            mean_emb = np.mean(segment_embs, axis=0)
            
            self.topic_checkpoints.append({
                'type': 'topic',
                'start_id': self.current_topic_messages[0]['id'],
                'end_id': self.current_topic_messages[-1]['id'],
                'messages': self.current_topic_messages,
                'summary': summary,
                'embedding': mean_emb
            })
            print(f"Created Topic Checkpoint: msgs {self.current_topic_messages[0]['id']}-{self.current_topic_messages[-1]['id']}")
            
            # Reset topic state
            self.current_topic_messages = []
            self.current_topic_embedding = None
        
        self.current_topic_messages.append(message)
        self._update_topic_embedding(emb)
        
        # Fixed Interval Message Checkpoint
        if len(self.all_messages) % self.checkpoint_interval == 0:
            chunk = self.all_messages[-self.checkpoint_interval:]
            summary = self._summarize_chunk(chunk)
            
            chunk_embs = [m['embedding'] for m in chunk]
            mean_emb = np.mean(chunk_embs, axis=0)
            
            self.msg_100_checkpoints.append({
                'type': '100_msg',
                'start_id': chunk[0]['id'],
                'end_id': chunk[-1]['id'],
                'messages': chunk,
                'summary': summary,
                'embedding': mean_emb
            })
            print(f"Created 100-Message Checkpoint: msgs {chunk[0]['id']}-{chunk[-1]['id']}")

    def finalize(self):
        # Process remaining messages as a final topic checkpoint
        if self.current_topic_messages:
            summary = self._summarize_chunk(self.current_topic_messages)
            segment_embs = [m['embedding'] for m in self.current_topic_messages]
            mean_emb = np.mean(segment_embs, axis=0)
            
            self.topic_checkpoints.append({
                'type': 'topic',
                'start_id': self.current_topic_messages[0]['id'],
                'end_id': self.current_topic_messages[-1]['id'],
                'messages': self.current_topic_messages,
                'summary': summary,
                'embedding': mean_emb
            })
            print(f"Created Final Topic Checkpoint: msgs {self.current_topic_messages[0]['id']}-{self.current_topic_messages[-1]['id']}")
            self.current_topic_messages = []
