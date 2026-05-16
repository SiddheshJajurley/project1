import os
import json
from src.data_processing import parse_conversations
from src.checkpointing import CheckpointManager
from src.persona_extraction import extract_persona
from src.retrieval import RetrievalSystem

def run_pipeline():
    print("Starting pipeline...")
    
    # 1. Parse Data
    messages = parse_conversations('data/conversations.csv')
    print(f"Parsed {len(messages)} messages total.")


    
    # The task explicitly requires processing all messages chronologically.
    # Just keep: messages = parse_conversations('conversations.csv')
    
    # 2. Checkpointing & Summarization
    # You can change checkpoint_interval to any number of messages you want!
    manager = CheckpointManager(sim_threshold=0.3, checkpoint_interval=100)
    for i, msg in enumerate(messages):
        manager.process_message(msg)
        if i % 50 == 0:
            print(f"Processed {i}/{len(messages)} messages...")
            
    manager.finalize()
    
    if manager._vocab_built:
        import pickle
        with open('models/vectorizer.pkl','wb') as f: pickle.dump(manager.vectorizer, f)
        with open('models/svd.pkl','wb') as f: pickle.dump(manager.svd, f)
        print("Saved vectorizer and SVD for retrieval.")

    all_checkpoints = manager.topic_checkpoints + manager.msg_100_checkpoints
    print(f"Generated {len(manager.topic_checkpoints)} topic checkpoints and {len(manager.msg_100_checkpoints)} 100-msg checkpoints.")
    
    # Save checkpoints to disk for reference
    # We remove the full embedding arrays to save space in the raw JSON
    json_checkpoints = []
    for cp in all_checkpoints:
        cp_copy = cp.copy()
        if 'embedding' in cp_copy:
            del cp_copy['embedding'] # Remove numpy array before json serialization
        for m in cp_copy['messages']:
            if 'embedding' in m:
                del m['embedding']
        json_checkpoints.append(cp_copy)
        
    with open('data/checkpoints.json', 'w', encoding='utf-8') as f:
        json.dump(json_checkpoints, f, indent=4)
        
    # 3. Extract Persona & Persona Drift
    extract_persona(manager.topic_checkpoints, 'data/persona.json')
    from src.drift_detector import build_persona_timeline
    build_persona_timeline(manager.all_messages, 'data/persona_drift.json')

    
    # 4. Build Retrieval Index
    retrieval_sys = RetrievalSystem()
    retrieval_sys.build_index(all_checkpoints)
    
    print("Pipeline completed successfully! You can now run `streamlit run app.py`.")

if __name__ == "__main__":
    run_pipeline()
