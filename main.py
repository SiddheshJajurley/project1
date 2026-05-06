import os
import json
from src.data_processing import parse_conversations
from src.checkpointing import CheckpointManager
from src.persona_extraction import extract_persona
from src.retrieval import RetrievalSystem

def run_pipeline():
    print("Starting pipeline...")
    
    # 1. Parse Data
    messages = parse_conversations('conversations.csv')
    print(f"Parsed {len(messages)} messages total.")
    
    # LIMIT the messages to avoid hitting Gemini API rate limits on large datasets
    # Feel free to increase this or run on the full dataset if you have a paid tier!
    messages = messages[:1000]
    print(f"Processing first {len(messages)} messages for demonstration...")
    
    # 2. Checkpointing & Summarization
    # You can change checkpoint_interval to any number of messages you want!
    manager = CheckpointManager(sim_threshold=0.3, checkpoint_interval=100)
    for i, msg in enumerate(messages):
        manager.process_message(msg)
        if i % 50 == 0:
            print(f"Processed {i}/{len(messages)} messages...")
            
    manager.finalize()
    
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
        
    with open('checkpoints.json', 'w', encoding='utf-8') as f:
        json.dump(json_checkpoints, f, indent=4)
        
    # 3. Extract Persona
    extract_persona(manager.topic_checkpoints, 'persona.json')
    
    # 4. Build Retrieval Index
    retrieval_sys = RetrievalSystem()
    retrieval_sys.build_index(all_checkpoints)
    
    print("Pipeline completed successfully! You can now run `streamlit run app.py`.")

if __name__ == "__main__":
    run_pipeline()
