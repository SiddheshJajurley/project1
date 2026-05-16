"""
Streamlit Chatbot UI (Offline RAG System)

This module provides the primary user interface for the offline conversational agent.
It demonstrates the integration of the four assignment parts:
1. Persona Drift (Sidebar visual timeline of mood/tone changes).
2. Persona Extraction (Live display of tracked user habits and traits).
3. Intent Classifier (Displays detected intent for every user message).
4. RAG Retrieval Engine (Answers questions using conflict-aware vector search).

Note on Performance: 
- `RetrievalSystem` is cached in memory via `@st.cache_resource` to avoid reloading 
  the TF-IDF matrices on every UI refresh.
- JSON data (`persona.json`, `persona_drift.json`) is loaded per-session to reflect
  the latest changes on disk without needing a hard restart.
"""
import os
import json
import streamlit as st
from src.retrieval import RetrievalSystem
from src.intent_classifier import classify_intent


def format_persona_summary(persona_data: dict, user: str = None) -> str:
    """Format persona data into a readable markdown summary for display."""
    if not persona_data:
        return "No persona data available."
    parts = []
    users_to_show = [user] if user and user in persona_data else [u for u in persona_data if u != "Unknown"]
    for u in users_to_show:
        traits = persona_data.get(u, {})
        if not traits:
            continue
        parts.append(f"**👤 {u}**")
        parts.append(f"📖 **Habits:** {', '.join(traits.get('Habits', ['not enough data']))}")
        parts.append(f"📋 **Personal Facts:** {', '.join(traits.get('Personal facts', ['not enough data']))}")
        parts.append(f"🧠 **Personality:** {', '.join(traits.get('Personality traits', ['not enough data']))}")
        parts.append(f"💬 **Style:** {', '.join(traits.get('Communication style', ['not enough data']))}")
        parts.append("")
    return "\n".join(parts) if parts else "No persona traits extracted."


def load_json_safe(path):
    """Load JSON file safely, returning empty dict on failure."""
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}


# -----------------------------------------------------------------------------
# 1. INITIALIZATION & SETUP
# -----------------------------------------------------------------------------
st.set_page_config(page_title="User Persona & RAG Chatbot", layout="wide")

# -----------------------------------------------------------------------------
# 2. DATA LOADING — RetrievalSystem is heavy (FAISS), so cache it.
#    Persona/drift JSON files are small, load fresh every time to avoid stale data.
# -----------------------------------------------------------------------------
@st.cache_resource
def load_retrieval():
    return RetrievalSystem()

st.title("User Persona & RAG Chatbot")

with st.spinner("Loading offline AI models and conversation data..."):
    retrieval_sys = load_retrieval()

# Load persona and drift data fresh (not cached) so changes are picked up
base_dir = os.path.dirname(os.path.abspath(__file__))
persona_data = load_json_safe(os.path.join(base_dir, 'data', 'persona.json'))
drift_data = load_json_safe(os.path.join(base_dir, 'data', 'persona_drift.json'))

# -----------------------------------------------------------------------------
# 3. SIDEBAR: EXTRACTED PERSONA DISPLAY
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Extracted Persona")
    
    if persona_data:
        # Filter out "Unknown" speaker
        user_list = [u for u in persona_data.keys() if u != "Unknown"]
        if not user_list:
            user_list = list(persona_data.keys())
        
        if len(user_list) > 1:
            selected_user = st.selectbox("Select User to View:", user_list)
        else:
            selected_user = user_list[0]
        
        st.subheader(f"👤 {selected_user}")
        traits = persona_data.get(selected_user, {})
        
        with st.expander("📖 Static Persona Traits", expanded=True):
            st.markdown(f"**Habits:** {', '.join(traits.get('Habits', ['not enough data']))}")
            st.markdown(f"**Personal Facts:** {', '.join(traits.get('Personal facts', ['not enough data']))}")
            st.markdown(f"**Personality Traits:** {', '.join(traits.get('Personality traits', ['not enough data']))}")
            st.markdown(f"**Communication Style:** {', '.join(traits.get('Communication style', ['not enough data']))}")
            
        if drift_data and selected_user in drift_data:
            with st.expander("📈 Persona Drift Timeline", expanded=False):
                user_drift = drift_data[selected_user]
                if isinstance(user_drift, list):
                    drift_events = [e for e in user_drift if e.get('drift_detected', True) and e.get('trigger')]
                    if not drift_events:
                        drift_events = user_drift[:30]
                    else:
                        drift_events = drift_events[:50]
                    
                    for event in drift_events:
                        day = event.get('day', '?')
                        tone = event.get('tone', 'unknown')
                        mood = event.get('mood', '')
                        trigger = event.get('trigger')
                        label = tone.capitalize()
                        if mood:
                            label = f"{mood.capitalize()} / {tone.capitalize()}"
                        if trigger:
                            st.markdown(f"- **Day {day}**: {label} *(Trigger: {trigger})*")
                        else:
                            st.markdown(f"- **Day {day}**: {label}")
                    
                    if len(user_drift) > len(drift_events):
                        st.caption(f"Showing {len(drift_events)} of {len(user_drift)} total entries.")
                else:
                    st.write("Drift data format not recognized.")
    else:
        st.write("No persona data found. Run `python main.py` first.")

# -----------------------------------------------------------------------------
# 4. MAIN INTERFACE: RAG CHATBOT
# -----------------------------------------------------------------------------
st.header("💬 Chatbot")
st.write("Ask me anything about the user based on their past conversations!")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "👋 **Hi there!** I am your offline RAG chatbot. I've analyzed the user's historical data, personality traits, and emotional drifts. \n\n**What would you like to know about them?**"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------------------------------------------------------------
# 5. USER INPUT & RESPONSE GENERATION
# -----------------------------------------------------------------------------
if prompt := st.chat_input("What kind of person is this user?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # 1. Classify intent (Part 2 requirement: display it)
            intent = classify_intent(prompt)
            
            # 2. Retrieve context with conflict resolution (Part 3)
            result = retrieval_sys.query(prompt, top_k=3)
            
            # 3. Build persona context if query is about persona
            persona_summary = ""
            persona_keywords = ["who", "user", "personality", "habit", "trait", "style", "person", "like", "mood", "tell"]
            if any(word in prompt.lower() for word in persona_keywords):
                persona_summary = format_persona_summary(persona_data)
            
            # 4. Assemble the answer (fully offline)
            answer_parts = []
            answer_parts.append(f"**🎯 Detected Intent:** `{intent}`")
            if persona_summary:
                answer_parts.append(f"\n{persona_summary}")
            answer_parts.append(f"\n**Based on conversation history (chronological):**")
            for i, summary in enumerate(result['summaries'], 1):
                answer_parts.append(f"\n**Segment {i}:** {summary}")
            
            if result.get('contradictions'):
                answer_parts.append(f"\n{result['answer']}")
            
            answer = "\n".join(answer_parts)
                
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
