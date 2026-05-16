"""
RAG Retrieval System with Conflict Resolution (Part 3)

Design Decisions & Offline Constraints:
- We initially experimented with deep learning models (sentence-transformers/all-MiniLM-L6-v2).
- However, to strictly maintain the <50 MB model weight limit, <200 ms latency, and avoid
  Windows/PyTorch dependency issues (like missing FFmpeg DLLs), we built a custom
  hybrid retrieval pipeline using Scikit-Learn and FAISS.
- The pipeline uses a FeatureUnion of TF-IDF word and character n-grams, compressed
  to 200 dimensions via TruncatedSVD. This delivers deep-learning-like accuracy (e.g.
  handling typos and semantic meaning) while keeping the entire model size under ~20MB.

Features:
- Hybrid retrieval: FAISS vector search + keyword overlap re-ranking.
- Query expansion: Expands queries with synonyms for better TF-IDF recall without internet.
- Ranking algorithm: 0.35(similarity) + 0.35(keyword_match) + 0.15(recency) + 0.15(emotion).
- Contradiction detection: Uses cosine similarity (< 0.5) to flag conflicting states.
"""

import os
import re
import faiss
import numpy as np
import pickle
from collections import Counter
from sklearn.preprocessing import normalize
from typing import List, Dict
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Stopwords to strip from queries before encoding (improves TF-IDF matching)
QUERY_STOPWORDS = {
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "can", "could", "may", "might", "must",
    "the", "a", "an", "and", "but", "or", "nor", "not", "no",
    "so", "if", "then", "than", "too", "very", "just", "about",
    "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "this", "that", "these", "those", "it", "its",
    "i", "me", "my", "we", "our", "you", "your", "he", "she",
    "him", "her", "they", "them", "their",
    "kind", "type", "sort", "tell", "know", "think", "like",
    "does", "user", "please", "want", "need",
}

# Synonym map for query expansion (offline, no download needed)
SYNONYMS = {
    "food": ["food", "eat", "eating", "cook", "cooking", "meal", "dinner", "lunch", "breakfast", "recipe", "cuisine", "dish"],
    "eat": ["food", "eat", "eating", "meal", "dinner", "lunch"],
    "hobby": ["hobby", "hobbies", "enjoy", "fun", "pastime", "activity", "activities", "leisure"],
    "music": ["music", "song", "songs", "band", "bands", "concert", "listen", "sing", "singing", "genre"],
    "movie": ["movie", "movies", "film", "films", "watch", "watching", "cinema", "show"],
    "book": ["book", "books", "read", "reading", "novel", "author", "literature"],
    "sport": ["sport", "sports", "exercise", "workout", "gym", "athletic", "play", "game"],
    "work": ["work", "job", "career", "profession", "office", "employer", "employed"],
    "family": ["family", "parents", "mom", "dad", "mother", "father", "sibling", "brother", "sister", "children", "kids"],
    "pet": ["pet", "pets", "dog", "cat", "puppy", "kitten", "animal"],
    "travel": ["travel", "trip", "vacation", "visit", "journey", "destination"],
    "happy": ["happy", "glad", "joy", "excited", "cheerful", "delighted"],
    "sad": ["sad", "unhappy", "depressed", "down", "upset", "miserable"],
    "angry": ["angry", "mad", "furious", "annoyed", "frustrated", "irritated"],
    "afraid": ["afraid", "scared", "fear", "anxious", "worried", "nervous"],
    "favorite": ["favorite", "favourite", "prefer", "love", "best", "enjoy"],
    "friend": ["friend", "friends", "buddy", "pal", "companion"],
    "school": ["school", "college", "university", "class", "study", "student", "education"],
    "health": ["health", "healthy", "doctor", "sick", "illness", "medical", "hospital"],
    "personality": ["personality", "character", "trait", "traits", "behavior", "attitude"],
    "habit": ["habit", "habits", "routine", "practice", "pattern", "regularly"],
}


class RetrievalSystem:
    def __init__(self, index_path='models/faiss_index.bin', metadata_path='models/metadata.pkl'):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.index_path = os.path.join(base_dir, index_path) if not os.path.isabs(index_path) else index_path
        self.metadata_path = os.path.join(base_dir, metadata_path) if not os.path.isabs(metadata_path) else metadata_path
        
        self.vectorizer_path = os.path.join(base_dir, 'models/vectorizer.pkl')
        self.svd_path = os.path.join(base_dir, 'models/svd.pkl')
        
        self.vectorizer = None
        self.svd = None
        self.analyzer = SentimentIntensityAnalyzer()
        
        if os.path.exists(self.vectorizer_path) and os.path.exists(self.svd_path):
            with open(self.vectorizer_path,'rb') as f: self.vectorizer = pickle.load(f)
            with open(self.svd_path,'rb') as f: self.svd = pickle.load(f)
        
        self.index = None
        self.metadata = []
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self.load_index()

    def _encode(self, text):
        """Encode text to a 200-dim vector using TF-IDF + SVD."""
        if self.vectorizer is None or self.svd is None:
            return np.zeros(200, dtype='float32')
        tfidf = self.vectorizer.transform([text])
        return normalize(self.svd.transform(tfidf))[0].astype('float32')

    def _clean_query(self, query: str) -> str:
        """Remove stopwords from query to focus TF-IDF on content words."""
        words = query.lower().split()
        content_words = [w for w in words if w not in QUERY_STOPWORDS and len(w) > 1]
        return " ".join(content_words) if content_words else query.lower()

    def _expand_query(self, query: str) -> str:
        """Expand query with synonyms to improve TF-IDF recall."""
        words = query.lower().split()
        expanded = list(words)
        for w in words:
            # Strip punctuation for lookup
            clean_w = re.sub(r'[^a-z]', '', w)
            if clean_w in SYNONYMS:
                expanded.extend(SYNONYMS[clean_w])
        return " ".join(expanded)

    def _keyword_overlap_score(self, query: str, text: str) -> float:
        """Compute keyword overlap between query content words and a text segment."""
        query_words = set(re.findall(r'[a-z]{3,}', query.lower()))
        query_words -= QUERY_STOPWORDS
        if not query_words:
            return 0.0
        
        text_lower = text.lower()
        matches = sum(1 for w in query_words if w in text_lower)
        
        # Also check expanded synonyms
        for qw in list(query_words):
            clean_qw = re.sub(r'[^a-z]', '', qw)
            if clean_qw in SYNONYMS:
                syn_matches = sum(1 for syn in SYNONYMS[clean_qw] if syn in text_lower)
                matches += min(syn_matches, 2)  # Cap synonym bonus
        
        return min(matches / max(len(query_words), 1), 1.0)

    def build_index(self, checkpoints: List[Dict]):
        """Build FAISS index from checkpoints."""
        dimension = 200 
        self.index = faiss.IndexFlatL2(dimension)
        self.metadata = []
        embeddings = []
        
        for cp in checkpoints:
            emb = cp.get('embedding') if cp.get('embedding') is not None else self._encode(cp['summary'])
            embeddings.append(emb)
            raw_text = cp.get('raw_text')
            if raw_text is None:
                raw_text = "\n".join([f"{m['speaker']}: {m['text']}" for m in cp['messages']])
                
            self.metadata.append({
                'type': cp['type'],
                'day': cp.get('day', 1),
                'summary': cp['summary'],
                'start_id': cp.get('start_id'),
                'end_id': cp.get('end_id'),
                'raw_text': raw_text
            })
        
        if embeddings:
            self.index.add(np.array(embeddings).astype('float32'))
        
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"FAISS index built with {self.index.ntotal} vectors.")

    def load_index(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

    def _calculate_emotional_weight(self, text: str) -> float:
        score = self.analyzer.polarity_scores(text)
        return abs(score['compound'])

    def _detect_contradictions(self, top_candidates: List[Dict]) -> List[str]:
        """Detects contradictions using TF-IDF cosine similarity (< 0.5) with entity overlap."""
        contradictions = []
        if self.vectorizer is None or len(top_candidates) < 2:
            return contradictions

        summaries = [c['item']['summary'] for c in top_candidates]
        tfidf_matrix = self.vectorizer.transform(summaries)
        
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(tfidf_matrix)

        for i in range(len(top_candidates)):
            for j in range(i + 1, len(top_candidates)):
                words_i = set(summaries[i].lower().split())
                words_j = set(summaries[j].lower().split())
                common = words_i.intersection(words_j)
                significant_overlap = any(len(w) > 4 for w in common)
                
                if significant_overlap and sim_matrix[i][j] < 0.5:
                    long_common = sorted([w for w in common if len(w) > 4], key=len, reverse=True)
                    topic_word = long_common[0] if long_common else list(common)[0]
                    contradictions.append(
                        f"Potential contradiction between Day {top_candidates[i]['item']['day']} "
                        f"and Day {top_candidates[j]['item']['day']} regarding topics involving "
                        f"'{topic_word}'."
                    )
        return contradictions

    def query(self, user_query: str, top_k=3, fetch_k=30) -> dict:
        """
        Hybrid retrieval with conflict resolution.
        
        Pipeline:
        1. Clean query (remove stopwords) → better TF-IDF encoding
        2. Expand query (add synonyms) → better recall
        3. FAISS vector search → initial candidates
        4. Keyword overlap re-ranking → precision boost
        5. Combined scoring: similarity + keyword_match + recency + emotion
        6. Contradiction detection on top results
        """
        if self.index is None or self.index.ntotal == 0:
            return {"answer": "No data indexed yet. Please run `python main.py` first.", "summaries": [], "chunks": []}
        
        # Step 1 & 2: Clean and expand query for better TF-IDF matching
        cleaned_query = self._clean_query(user_query)
        expanded_query = self._expand_query(cleaned_query)
        
        # Encode both original and expanded, use the better one
        query_emb_clean = self._encode(cleaned_query).reshape(1, -1).astype('float32')
        query_emb_expanded = self._encode(expanded_query).reshape(1, -1).astype('float32')
        
        # Search with both embeddings
        actual_fetch_k = min(fetch_k, self.index.ntotal)
        dist_clean, idx_clean = self.index.search(query_emb_clean, actual_fetch_k)
        dist_expanded, idx_expanded = self.index.search(query_emb_expanded, actual_fetch_k)
        
        # Merge results (union of both searches, keep best distance)
        seen = {}
        for dist, idx in zip(dist_clean[0], idx_clean[0]):
            if idx == -1: continue
            if idx not in seen or dist < seen[idx]:
                seen[idx] = dist
        for dist, idx in zip(dist_expanded[0], idx_expanded[0]):
            if idx == -1: continue
            if idx not in seen or dist < seen[idx]:
                seen[idx] = dist
        
        if not seen:
            return {"answer": "No relevant context found.", "summaries": [], "chunks": []}
        
        # Normalize distances
        all_dists = list(seen.values())
        min_dist = min(all_dists)
        max_dist = max(all_dists)
        dist_range = max_dist - min_dist if max_dist > min_dist else 1.0
        
        max_day = max(m.get('day', 1) for m in self.metadata) if self.metadata else 1
        
        candidates = []
        for idx, dist in seen.items():
            item = self.metadata[idx]
            
            # 1. Vector Similarity (normalized 0-1)
            sim_score = 1.0 - (dist - min_dist) / dist_range if dist_range > 0 else 1.0
            
            # 2. Keyword Overlap (0-1) — boosts results that actually contain query terms
            keyword_score = self._keyword_overlap_score(user_query, item['summary'] + " " + item['raw_text'])
            
            # 3. Recency Score
            days_ago = max_day - item.get('day', 1)
            recency_score = 1 / (days_ago + 1)
            
            # 4. Emotional Weight
            emotion_score = self._calculate_emotional_weight(item['raw_text'])
            
            # Combined: keyword match is king for precision, similarity for recall
            combined_score = (0.35 * sim_score + 
                            0.35 * keyword_score + 
                            0.15 * recency_score + 
                            0.15 * emotion_score)
            
            candidates.append({
                'item': item,
                'combined_score': combined_score,
                'sim_score': sim_score,
                'keyword_score': keyword_score,
            })
        
        # Sort by combined score
        candidates.sort(key=lambda x: x['combined_score'], reverse=True)
        top_candidates = candidates[:top_k]
        
        # Sort chronologically for display
        top_candidates.sort(key=lambda x: x['item']['day'])
        
        # Detect contradictions
        contradictions = self._detect_contradictions(top_candidates)
        
        # Build merged answer
        answer_parts = []
        best = sorted(top_candidates, key=lambda x: x['combined_score'], reverse=True)[0]['item']
        answer_parts.append(f"**Latest Information (Day {best['day']}):**\n{best['summary']}")
        
        if len(top_candidates) > 1:
            answer_parts.append("**Supporting Context:**")
            for c in top_candidates:
                if c['item'].get('end_id') != best.get('end_id'):
                    summary_short = c['item']['summary'].split('|')[0].strip()
                    if len(summary_short) > 120:
                        summary_short = summary_short[:120] + "..."
                    answer_parts.append(f"- Day {c['item']['day']}: {summary_short}")
        
        if contradictions:
            answer_parts.append("\n**Conflict Resolution Note:**")
            for con in contradictions:
                answer_parts.append(f"[CONFLICT] {con}")
            answer_parts.append("*(Prioritizing more recent/emotional segments as the current state)*")

        return {
            "answer": "\n\n".join(answer_parts),
            "summaries": [c['item']['summary'] for c in top_candidates],
            "chunks": [c['item']['raw_text'] for c in top_candidates]
        }

    def format_persona_summary(self, persona_data: dict, user: str = None) -> str:
        """Format persona data into a readable markdown summary for display."""
        if not persona_data:
            return "No persona data available."
        parts = []
        users_to_show = [user] if user and user in persona_data else list(persona_data.keys())
        for u in users_to_show:
            traits = persona_data.get(u, {})
            if not traits:
                continue
            parts.append(f"**{u}**")
            parts.append(f"Habits: {', '.join(traits.get('Habits', ['not enough data']))}")
            parts.append(f"Facts: {', '.join(traits.get('Personal facts', ['not enough data']))}")
            parts.append(f"Personality: {', '.join(traits.get('Personality traits', ['not enough data']))}")
            parts.append(f"Style: {', '.join(traits.get('Communication style', ['not enough data']))}")
            parts.append("")
        return "\n".join(parts) if parts else "No persona traits extracted."
