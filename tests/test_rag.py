
import sys
import os
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import RetrievalSystem

def test_rag(query_text):
    print(f"Testing RAG with query: '{query_text}'")
    
    # Initialize the retrieval system
    # It should automatically load models/faiss_index.bin and models/metadata.pkl
    try:
        retrieval_sys = RetrievalSystem()
        
        if retrieval_sys.index is None:
            print("Error: FAISS index not loaded. Make sure models/faiss_index.bin exists.")
            return

        print("Index loaded successfully.")
        
        # Run a query
        result = retrieval_sys.query(query_text, top_k=3)
        
        print("\n--- Answer ---")
        print(result['answer'])
        
        print("\n--- Summaries ---")
        for i, s in enumerate(result['summaries'], 1):
            print(f"{i}. {s}")
            
        print("\n--- Raw Text (First 200 chars of first chunk) ---")
        if result['chunks']:
            print(result['chunks'][0][:200] + "...")
        else:
            print("No chunks retrieved.")
            
    except Exception as e:
        print(f"An error occurred during RAG test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_query = "What does the user like to talk about?"
    if len(sys.argv) > 1:
        test_query = " ".join(sys.argv[1:])
    
    test_rag(test_query)
