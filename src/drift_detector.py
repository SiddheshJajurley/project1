"""
Drift Detector Module (Part 1 - Persona Drift Detection)
Detects per-day mood and tone changes using VADER sentiment analysis
and keyword heuristics. Extracts triggers via regex. Fully offline.
"""

import json
import re
import os
from collections import defaultdict, Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class DriftDetector:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        
    def _get_mood(self, compound_score: float) -> str:
        """Map VADER compound score to a mood label."""
        if compound_score >= 0.05:
            return "positive"
        elif compound_score <= -0.05:
            return "negative"
        return "neutral"
    
    def _get_tone(self, messages: list) -> str:
        """Determine tone from keyword heuristics."""
        TONE_LEXICON = {
            "formal": ["please", "thank you", "appreciate", "sincerely", "regards", "would you", "could you"],
            "casual": ["hey", "yeah", "cool", "awesome", "whatever", "nah", "yep", "dude", "man"],
            "frustrated": ["angry", "annoyed", "frustrated", "hate", "stupid", "idiot", "annoying", "terrible", "worst", "ugh"],
            "playful": ["joke", "fun", "game", "kidding", "haha", "lol", "lmao", "silly", "crazy", "funny"],
        }
        combined = " ".join(m["text"].lower() for m in messages)
        scores = Counter()
        for tone, keywords in TONE_LEXICON.items():
            scores[tone] = sum(combined.count(kw) for kw in keywords)
        
        if "?" in combined:
            scores["curious"] = scores.get("curious", 0) + combined.count("?")
        if "!" in combined:
            scores["frustrated"] += int(combined.count("!") * 0.5)
            scores["playful"] += int(combined.count("!") * 0.5)
        
        if not scores or max(scores.values()) == 0:
            return "neutral"
        return scores.most_common(1)[0][0]

    def _extract_trigger(self, messages):
        """Extracts potential triggers (topics/entities) from messages using regex only."""
        words = []
        for m in messages:
            # Capitalized words (proper nouns / names)
            matches = re.findall(r'\b[A-Z][a-z]+\b', m['text'])
            words.extend(matches)
            
            # Common trigger keywords
            triggers = re.findall(
                r'\b(work|family|money|health|school|project|deadline|meeting|doctor|'
                r'travel|trip|exam|interview|wedding|birthday|breakup|promotion|job|'
                r'college|relationship|friend|parent|boss|stress|anxiety|vacation)\b',
                m['text'].lower()
            )
            words.extend(triggers)
            
        if not words:
            return "unknown topic"
            
        counts = Counter(words)
        return counts.most_common(1)[0][0].lower()

    def build_persona_timeline(self, all_messages, output_path='data/persona_drift.json'):
        """
        Processes messages grouped by user and day to detect persona drift.
        
        For each day per user:
          - Computes mood (positive/neutral/negative) via VADER
          - Computes tone (formal/casual/frustrated/playful) via keyword heuristics
          - Compares with previous day; if changed, records drift + trigger
          
        Output: dict keyed by user, each value is a list of day-level entries.
        Also saves to output_path as JSON.
        """
        # Group by user first
        user_messages = defaultdict(lambda: defaultdict(list))
        for msg in all_messages:
            user_messages[msg['speaker']][msg['day']].append(msg)
            
        full_timeline = {}
        
        for user, days_data in user_messages.items():
            if user == "Unknown":
                continue
                
            timeline = []
            days = sorted(days_data.keys())
            prev_mood = None
            prev_tone = None
            
            for day in days:
                daily_msgs = days_data[day]
                full_text = " ".join([m['text'] for m in daily_msgs])
                
                if not full_text.strip():
                    continue
                    
                # VADER sentiment for mood
                score = self.analyzer.polarity_scores(full_text)
                compound = score['compound']
                mood = self._get_mood(compound)
                tone = self._get_tone(daily_msgs)
                
                drift_detected = False
                trigger = None
                
                if prev_mood and (mood != prev_mood or tone != prev_tone):
                    drift_detected = True
                    trigger = self._extract_trigger(daily_msgs)
                
                timeline.append({
                    "day": day,
                    "mood": mood,
                    "tone": tone,
                    "sentiment_score": round(compound, 4),
                    "drift_detected": drift_detected,
                    "trigger": trigger
                })
                
                prev_mood = mood
                prev_tone = tone
            
            full_timeline[user] = timeline
            
        # Save to disk
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(full_timeline, f, indent=4)
            
        print(f"Persona drift timeline saved to {output_path}")
        return full_timeline


def build_persona_timeline(all_messages, output_path='data/persona_drift.json'):
    """Module-level convenience function called by main.py."""
    detector = DriftDetector()
    return detector.build_persona_timeline(all_messages, output_path)


if __name__ == "__main__":
    # Quick test with mock data
    mock_messages = [
        {'day': 1, 'speaker': 'User 1', 'text': 'I am really excited about this new project!'},
        {'day': 1, 'speaker': 'User 1', 'text': 'It seems very interesting.'},
        {'day': 2, 'speaker': 'User 1', 'text': 'The project is okay, but I am feeling a bit tired.'},
        {'day': 3, 'speaker': 'User 1', 'text': 'I am so frustrated with the deadline! This is terrible.'},
    ]
    timeline = build_persona_timeline(mock_messages, 'data/persona_drift.json')
    for user, events in timeline.items():
        print(f"\n{user}:")
        for e in events:
            print(f"  Day {e['day']}: mood={e['mood']}, tone={e['tone']}, "
                  f"drift={e['drift_detected']}, trigger={e['trigger']}")
