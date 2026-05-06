import os
import json
import google.generativeai as genai
from typing import List, Dict

def extract_persona(checkpoints: List[Dict], output_file='persona.json'):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Warning: GEMINI_API_KEY not found. Skipping persona extraction.")
        return

    # Combine all topic summaries into a single context
    # If the conversation is too large, we might just use the 100-message checkpoints
    # or limit the context. For now, we'll join all topic summaries.
    summaries = [cp['summary'] for cp in checkpoints if cp['type'] == 'topic']
    context = "\n\n".join(summaries)
    
    # Also include some raw messages for communication style
    # We sample a few messages from the first checkpoint
    sample_msgs = ""
    if checkpoints and checkpoints[0]['messages']:
        sample_msgs = "\n".join([f"{m['speaker']}: {m['text']}" for m in checkpoints[0]['messages'][:20]])

    prompt = f"""
    Based on the following conversation summaries and sample messages, extract the persona for both User 1 and User 2.
    
    You must extract the following 4 categories for EACH user:
    1. Habits (e.g., late sleeper, food habits, hobbies)
    2. Personal facts (relationships, events, occupation, location)
    3. Personality traits (funny, serious, emotional, analytical, etc.)
    4. Communication style (short messages, tone, emoji usage)

    Return ONLY a valid JSON object with the following structure, with no markdown formatting or backticks:
    {{
        "User 1": {{
            "Habits": ["..."],
            "Personal facts": ["..."],
            "Personality traits": ["..."],
            "Communication style": ["..."]
        }},
        "User 2": {{
            "Habits": ["..."],
            "Personal facts": ["..."],
            "Personality traits": ["..."],
            "Communication style": ["..."]
        }}
    }}

    Conversation Summaries:
    {context}

    Sample Raw Messages (for communication style context):
    {sample_msgs}
    """

    model = genai.GenerativeModel('gemini-flash-latest')
    
    try:
        print("Extracting persona using Gemini...")
        response = model.generate_content(prompt)
        text = response.text.strip()
        # Clean up if the model includes markdown
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
            
        persona_data = json.loads(text.strip())
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(persona_data, f, indent=4)
        print(f"Persona saved to {output_file}")
        
    except Exception as e:
        print(f"Error during persona extraction: {e}")

if __name__ == "__main__":
    # Test with dummy data
    extract_persona([
        {'type': 'topic', 'summary': 'User 1 talks about moving to Portland and pursuing culinary dreams. User 2 is from Portland and recommends Powells Books.', 'messages': []}
    ], 'dummy_persona.json')
