import os
import faiss
import numpy as np
import pickle
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from typing import List, Dict

class RetrievalSystem:
    def __init__(self, index_path='faiss_index.bin', metadata_path='metadata.pkl'):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.llm = genai.GenerativeModel('gemini-flash-latest')
        
        self.index = None
        self.metadata = []
        
        # Load if exists
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self.load_index()

    def build_index(self, checkpoints: List[Dict]):
        """
        Builds a FAISS index from the provided checkpoints (topics & 100-msg chunks).
        """
        print("Building FAISS index...")
        dimension = 384 # Dimension for all-MiniLM-L6-v2
        self.index = faiss.IndexFlatL2(dimension)
        self.metadata = []
        
        embeddings = []
        
        for cp in checkpoints:
            # We already computed embedding in CheckpointManager, but let's be safe
            if 'embedding' in cp and cp['embedding'] is not None:
                emb = cp['embedding']
            else:
                emb = self.embedding_model.encode(cp['summary'])
                
            embeddings.append(emb)
            self.metadata.append({
                'type': cp['type'],
                'summary': cp['summary'],
                'start_id': cp.get('start_id'),
                'end_id': cp.get('end_id'),
                # Store the raw text of the messages
                'raw_text': "\n".join([f"{m['speaker']}: {m['text']}" for m in cp['messages']])
            })
            
        embeddings_np = np.array(embeddings).astype('float32')
        self.index.add(embeddings_np)
        
        # Save to disk
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
            
        print(f"Index built with {len(self.metadata)} items.")

    def load_index(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

    def query(self, user_query: str, top_k=3) -> str:
        if self.index is None:
            return "Index not built. Please process the dataset first."
            
        query_emb = self.embedding_model.encode([user_query]).astype('float32')
        distances, indices = self.index.search(query_emb, top_k)
        
        retrieved_summaries = []
        retrieved_chunks = []
        
        for idx in indices[0]:
            if idx == -1:
                continue
            item = self.metadata[idx]
            if item['type'] == 'topic':
                retrieved_summaries.append(item['summary'])
                retrieved_chunks.append(item['raw_text'])
            else:
                # 100 msg chunk
                retrieved_summaries.append(item['summary'])
                retrieved_chunks.append(item['raw_text'])
                
        # Combine to generate answer
        context_summaries = "\n\n".join([f"Summary {i+1}: {s}" for i, s in enumerate(retrieved_summaries)])
        context_chunks = "\n\n".join([f"Chunk {i+1}:\n{c}" for i, c in enumerate(retrieved_chunks)])
        
        prompt = f"""
        You are a helpful chatbot answering questions about a user's conversation history.
        Use the following retrieved topic summaries and raw message chunks to answer the user's question.
        
        User Query: {user_query}
        
        Retrieved Summaries:
        {context_summaries}
        
        Retrieved Raw Message Chunks:
        {context_chunks}
        
        Answer based ONLY on the provided context. If the answer is not in the context, say so.
        """
        
        try:
            response = self.llm.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"Error during LLM query: {e}")
            return "Sorry, an error occurred while processing your query."
