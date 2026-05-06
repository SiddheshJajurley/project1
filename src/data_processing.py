import csv
import re
from typing import List, Dict

def parse_conversations(filepath: str) -> List[Dict]:
    """
    Parses conversations from a CSV where each row is a full conversation day.
    Returns a flattened chronological list of messages.
    """
    messages = []
    message_id = 0
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for day_index, row in enumerate(reader):
            if not row:
                continue
            
            # The entire conversation for the day is likely in the first column
            # if it was saved as a single quoted string containing newlines.
            daily_conversation = row[0]
            
            # Split by newline
            lines = daily_conversation.strip().split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Usually lines look like "User 1: Hi!"
                match = re.match(r'^(User \d+):\s*(.*)', line)
                if match:
                    speaker = match.group(1)
                    text = match.group(2)
                else:
                    # Fallback if no speaker found (might be continuation of previous line)
                    speaker = "Unknown"
                    text = line
                
                messages.append({
                    'id': message_id,
                    'day': day_index + 1,
                    'speaker': speaker,
                    'text': text
                })
                message_id += 1
                
    return messages

if __name__ == "__main__":
    msgs = parse_conversations('../conversations.csv')
    print(f"Total messages parsed: {len(msgs)}")
    print("First 5 messages:")
    for m in msgs[:5]:
        print(m)
