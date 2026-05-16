"""
Checkpoint Manager Module

This module processes chronologically ordered conversation segments and dynamically
groups them into coherent topics. It utilizes an internal streaming TF-IDF 
(FeatureUnion of Word + Char N-grams) to detect topic boundaries on-the-fly.

Features:
- Offline boundary detection using cosine similarity against rolling averages.
- Extractive summarization: Ranks sentences by term frequency.
- G-Set (Grow-only Set) synchronization representation for sequential merging.
"""

import os
import numpy as np
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from collections import Counter
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

STOPWORDS = {"i","me","my","you","your","we","it","the","a","an","is","am",
             "are","was","were","be","have","has","do","does","to","of","in",
             "on","at","for","with","that","this","and","or","not","just",
             "really","like","well","so","but","oh","ok","yeah","hey","hi"}

class CheckpointManager:
    def __init__(self, sim_threshold=0.3, rolling_window=5, checkpoint_interval=100):
        self.sim_threshold = sim_threshold
        # We build the TF-IDF vocabulary lazily after seeing enough messages
        self.vectorizer = None
        self.svd = None
        self._corpus_buffer = []   # collect texts to fit vectorizer on
        self._vocab_built = False
        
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

    def _get_embedding(self, text: str) -> np.ndarray:
        """Lazy-build vectorizer on first 200 messages, then use it."""
        self._corpus_buffer.append(text)
        
        # Build vocabulary after seeing enough messages
        if not self._vocab_built and len(self._corpus_buffer) >= 200:
            self._build_vectorizer()
        
        if not self._vocab_built:
            # Before vocab is ready, use a simple bag-of-words fallback
            return self._bow_fallback(text)
        
        tfidf = self.vectorizer.transform([text])
        emb = normalize(self.svd.transform(tfidf))[0]
        return emb

    def _build_vectorizer(self):
        from sklearn.pipeline import FeatureUnion
        
        word_v = TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True)
        char_v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=4000, sublinear_tf=True)
        
        self.vectorizer = FeatureUnion([("word", word_v), ("char", char_v)])
        
        self.vectorizer.fit(self._corpus_buffer)
        tfidf_matrix = self.vectorizer.transform(self._corpus_buffer)
        self.svd = TruncatedSVD(n_components=200, random_state=42)
        self.svd.fit(tfidf_matrix)
        self._vocab_built = True

    def _bow_fallback(self, text: str) -> np.ndarray:
        # Simple fallback before vocab is built
        vec = np.zeros(200)
        for word in text.lower().split():
            vec[hash(word) % 200] += 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _summarize_chunk(self, messages):
        if not messages:
            return ""
        # Score each message by frequency of content words in this segment
        all_words = []
        token_lists = []
        for m in messages:
            tokens = [w for w in re.findall(r"[a-z']+", m['text'].lower())
                      if w not in STOPWORDS and len(w) > 2]
            token_lists.append(tokens)
            all_words.extend(tokens)
        freq = Counter(all_words)
        top_terms = {t for t, _ in freq.most_common(15)}
        scored = [(sum(1 for t in tl if t in top_terms), i, m)
                  for i, (m, tl) in enumerate(zip(messages, token_lists))]
        scored.sort(key=lambda x: -x[0])
        top = sorted(scored[:4], key=lambda x: x[1])  # restore chronological order
        return " | ".join(f"{m['speaker']}: {m['text']}" for _, _, m in top)

    def process_message(self, message: Dict):
        self.all_messages.append(message)
        text = f"{message['speaker']}: {message['text']}"
        emb = self._get_embedding(text)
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
                'day': self.current_topic_messages[-1]['day'],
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
                'day': chunk[-1]['day'],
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
                'day': self.current_topic_messages[-1]['day'],
                'start_id': self.current_topic_messages[0]['id'],
                'end_id': self.current_topic_messages[-1]['id'],
                'messages': self.current_topic_messages,
                'summary': summary,
                'embedding': mean_emb
            })
            print(f"Created Final Topic Checkpoint: msgs {self.current_topic_messages[0]['id']}-{self.current_topic_messages[-1]['id']}")
            self.current_topic_messages = []

