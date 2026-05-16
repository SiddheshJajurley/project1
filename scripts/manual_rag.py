import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from src.retrieval import RetrievalSystem
from src.intent_classifier import classify_intent
from dotenv import load_dotenv

def manual_rag():
    load_dotenv()
    print("=== Manual RAG Testing Tool ===")
    
    # Initialize system
    print("Loading retrieval system...")
    try:
        retrieval_sys = RetrievalSystem()
    except Exception as e:
        print(f"Error initializing retrieval system: {e}")
        return

    # Load persona data if available
    persona_data = {}
    if os.path.exists('data/persona.json'):
        with open('data/persona.json', 'r') as f:
            persona_data = json.load(f)
        print("Persona data loaded.")
    else:
        print("Warning: data/persona.json not found.")

    # Ensure terminal can handle the output
    import sys
    import io
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    else:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    while True:
        print("\n" + "="*30)
        query = input("Enter your query (or 'exit' to quit): ").strip()
        
        if query.lower() in ['exit', 'quit', 'q']:
            break
        
        if not query:
            continue

        print("\nProcessing...")
        
        # 1. Classify Intent
        intent = classify_intent(query)
        print(f"Detected Intent: {intent}")
        
        # 2. Run Retrieval
        result = retrieval_sys.query(query, top_k=3)
        
        # 3. Check for Persona info
        persona_summary = ""
        if any(word in query.lower() for word in ["who", "user", "personality", "habit", "trait", "style", "person"]):
            user_list = list(persona_data.keys())
            if user_list:
                user = user_list[0]
                # Remove icons for terminal
                persona_summary = retrieval_sys.format_persona_summary(persona_data, user).replace("👤", "").replace("📖", "").replace("📈", "")

        # 4. Display Results
        if persona_summary:
            print("\n" + persona_summary)
            
        print("\n" + result['answer'])

        
        # 5. Check if LLM could be used
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key:
            print("\n[Note: LLM API key detected. In Streamlit, this would generate a natural response.]")
        else:
            print("\n[Note: No API key found. Using local retrieval segments only.]")

if __name__ == "__main__":
    manual_rag()
