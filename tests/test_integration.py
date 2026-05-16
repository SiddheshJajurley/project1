"""Quick integration test — verifies all components load and work."""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, os

print("Testing imports...")
from src.retrieval import RetrievalSystem
from src.intent_classifier import classify_intent

print("Loading RetrievalSystem...")
rs = RetrievalSystem()
print(f"  Index loaded: {rs.index is not None}, vectors: {rs.index.ntotal if rs.index else 0}")

print("Testing classify_intent...")
print(f"  remind me: {classify_intent('remind me to call')}")
print(f"  I feel sad: {classify_intent('I feel so sad')}")
print(f"  book table: {classify_intent('book a table for two')}")

print("Testing query...")
result = rs.query("what are the user habits", top_k=3)
print(f"  Answer length: {len(result['answer'])} chars")
print(f"  Answer preview: {result['answer'][:200]}...")

print("Testing format_persona_summary...")
persona = json.load(open("data/persona.json", "r"))
summary = rs.format_persona_summary(persona)
print(f"  Summary length: {len(summary)} chars")

print("Checking persona differences...")
users = [u for u in persona if u != "Unknown"]
for u in users:
    print(f"  {u}: habits={persona[u]['Habits']}, facts={persona[u]['Personal facts']}")

print("Loading drift data...")
drift = json.load(open("data/persona_drift.json", "r"))
for user in list(drift.keys())[:3]:
    entries = drift[user]
    drift_events = [e for e in entries if e.get("drift_detected") and e.get("trigger")]
    print(f"  {user}: {len(entries)} total, {len(drift_events)} drift events")

print()
print("ALL COMPONENTS WORKING!")
