import json
import re
from collections import Counter
from typing import List, Dict

STOPWORDS = {"i","me","my","you","your","we","it","the","a","an","is","am","are",
             "was","were","be","have","has","do","does","to","of","in","on","at",
             "for","with","that","this","and","or","not","just","really","like",
             "well","so","but","yeah","hey","hi","know","think","good","great"}

HABIT_PATTERNS = {
    "cook / foodie":    [r"\bcook\b", r"\brecipe\b", r"\bfood\b", r"\beat\b", r"\bbake\b"],
    "reader":           [r"\bread\b", r"\bbook\b", r"\bnovel\b", r"\blibrary\b"],
    "music lover":      [r"\bmusic\b", r"\bsong\b", r"\bband\b", r"\bconcert\b", r"\bsing\b"],
    "outdoor / active": [r"\bhike\b", r"\brun\b", r"\bexercise\b", r"\bgym\b", r"\bsport\b"],
    "traveler":         [r"\btravel\b", r"\btrip\b", r"\bvacation\b", r"\bfly\b"],
    "pet owner":        [r"\bdog\b", r"\bcat\b", r"\bpet\b", r"\bpuppy\b"],
    "gamer":            [r"\bgame\b", r"\bgaming\b", r"\bvideo game\b"],
    "movie / TV":       [r"\bmovie\b", r"\bwatch\b", r"\bshow\b", r"\bnetflix\b"],
    "late sleeper":     [r"\bstay up late\b", r"\bnight owl\b", r"\bup late\b"],
}

PERSONAL_FACT_PATTERNS = {
    "has siblings":   [r"\b(brother|sister|sibling)\b"],
    "has children":   [r"\bmy (kid|child|son|daughter|baby)\b"],
    "has partner":    [r"\bmy (husband|wife|boyfriend|girlfriend|partner)\b"],
    "student":        [r"\bcollege\b", r"\buniversity\b", r"\bstudying\b", r"\bdegree\b"],
    "employed":       [r"\bmy job\b", r"\bwork at\b", r"\bi work\b"],
}

TRAIT_PATTERNS = {
    "positive / optimistic": ["love","wonderful","amazing","great","excited","happy","enjoy"],
    "empathetic":            ["understand","feel","care","sorry","hope","support"],
    "humorous":              ["haha","lol","funny","joke","laugh","hilarious"],
    "curious":               ["wonder","interesting","fascinating","learn","curious"],
    "family-oriented":       ["family","parents","mom","dad","grandma","relatives"],
}

def _analyze_user(messages: List[Dict]) -> Dict:
    combined = " ".join(m["text"].lower() for m in messages)
    num_messages = len(messages)
    
    # Scale thresholds based on message count to differentiate users
    # For small datasets, use low thresholds; for large, use proportional ones
    habit_threshold = max(3, int(num_messages * 0.002))   # 0.2% of messages
    fact_threshold = max(2, int(num_messages * 0.001))    # 0.1% of messages
    trait_threshold = max(5, int(num_messages * 0.003))   # 0.3% of messages
    
    # Score-based approach: rank habits by frequency, pick top ones
    habit_scores = {}
    for habit, patterns in HABIT_PATTERNS.items():
        count = sum(len(re.findall(p, combined, re.I)) for p in patterns)
        if count >= habit_threshold:
            habit_scores[habit] = count
    
    # Rank and keep top habits (not all)
    sorted_habits = sorted(habit_scores.items(), key=lambda x: -x[1])
    habits = [h for h, _ in sorted_habits[:5]]  # Top 5 habits
    
    fact_scores = {}
    for fact, patterns in PERSONAL_FACT_PATTERNS.items():
        count = sum(len(re.findall(p, combined, re.I)) for p in patterns)
        if count >= fact_threshold:
            fact_scores[fact] = count
    sorted_facts = sorted(fact_scores.items(), key=lambda x: -x[1])
    personal_facts = [f for f, _ in sorted_facts[:4]]  # Top 4 facts
    
    trait_scores = {}
    for trait, keywords in TRAIT_PATTERNS.items():
        count = sum(combined.count(kw) for kw in keywords)
        if count >= trait_threshold:
            trait_scores[trait] = count
    sorted_traits = sorted(trait_scores.items(), key=lambda x: -x[1])
    traits = [t for t, _ in sorted_traits[:4]]  # Top 4 traits
    
    # Communication style — use more nuanced metrics
    lengths = [len(m["text"].split()) for m in messages]
    avg_len = sum(lengths) / max(len(lengths), 1)
    contractions = sum(1 for m in messages if re.search(
        r"\b(don't|can't|i'm|i've|it's|that's)\b", m["text"], re.I))
    questions = sum(1 for m in messages if "?" in m["text"])
    exclamations = sum(1 for m in messages if "!" in m["text"])
    
    style = []
    style.append("short messages" if avg_len < 8 else
                 "detailed messages" if avg_len > 15 else "conversational")
    contraction_ratio = contractions / max(num_messages, 1)
    style.append("very informal" if contraction_ratio > 0.3 else
                 "informal" if contraction_ratio > 0.15 else "formal")
    exclamation_ratio = exclamations / max(num_messages, 1)
    style.append("enthusiastic" if exclamation_ratio > 0.4 else
                 "expressive" if exclamation_ratio > 0.2 else "measured tone")
    question_ratio = questions / max(num_messages, 1)
    if question_ratio > 0.3:
        style.append("inquisitive")
    
    return {
        "Habits": habits or ["not enough data"],
        "Personal facts": personal_facts or ["not enough data"],
        "Personality traits": traits or ["not enough data"],
        "Communication style": style,
    }

def extract_persona(checkpoints: List[Dict], output_file='persona.json'):
    # Pull all messages out of checkpoints, split by speaker
    all_messages = []
    for cp in checkpoints:
        all_messages.extend(cp.get("messages", []))
    
    users = {}
    for m in all_messages:
        speaker = m.get("speaker", "Unknown")
        users.setdefault(speaker, []).append(m)
    
    persona_data = {speaker: _analyze_user(msgs) for speaker, msgs in users.items()}
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(persona_data, f, indent=4)
    print(f"Persona saved to {output_file}")
    return persona_data
