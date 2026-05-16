import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import RetrievalSystem

rs = RetrievalSystem()
print(f"Index: {rs.index.ntotal} vectors\n")

queries = [
    "what kind of food does user 1 like",
    "what are user 1 hobbies",
    "does user 2 have any pets",
    "what music does user 1 listen to",
    "is user 1 happy or sad",
    "what does user 2 do for work",
]

for q in queries:
    r = rs.query(q, top_k=3)
    print(f"Q: {q}")
    print(f"   Top result: {r['summaries'][0][:120]}...")
    print()
