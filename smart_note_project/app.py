import streamlit as st
from note_organizer import organize_notes
import re
from transformers import pipeline

@st.cache_resource
def get_assistant_model():
    # This model is good for conversation and is small enough to load.
    return pipeline("text-generation", model="distilgpt2")

# --- UI CONFIGURATION & STYLING ---
st.set_page_config(
    page_title="Smart Note Organizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .st-emotion-cache-1cpx9g8 {
        padding-top: 0rem;
    }
    .st-emotion-cache-16ya58u {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
    }
    .st-emotion-cache-16ya58u h3 {
        color: #333;
    }
    h1 {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1a1a1a;
    }
    h3 {
        font-size: 1.5rem;
        font-weight: bold;
        color: #1a1a1a;
        margin-top: 1rem;
    }
    .st-emotion-cache-p2wz4b {
        font-weight: bold;
        color: #1a1a1a;
    }
    .st-emotion-cache-ocqkz7 {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.75rem;
        border: none;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.2);
    }
    .st-emotion-cache-ocqkz7:hover {
        background-color: #45a049;
    }
    .st-emotion-cache-ocqkz7:active {
        box-shadow: inset 2px 2px 5px rgba(0,0,0,0.2);
    }
    .note-item {
        background-color: white;
        padding: 10px 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 10px;
        border-left: 5px solid #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# Main app title
st.title("📝 Smart Note Organizer")

# Navigation
page = st.sidebar.radio("Go to", ["Note Organizer", "AI Assistant"])

if page == "Note Organizer":
    st.write("Paste your notes below, and I'll use AI to automatically group and simplify them for you.")
    
    with st.form(key='note_form'):
        notes_input = st.text_area(
            "Enter your notes here:",
            height=300,
            placeholder="e.g. \n- Meeting with John to discuss the Q3 report. We need to finalize the budget and a new marketing strategy. \n- I bought a new MacBook Pro today. It's so fast. The M2 chip is incredible. \n- The project's deadline is next Friday. We must complete all tasks related to the database migration by Wednesday."
        )
        submit_button = st.form_submit_button(label="Organize & Simplify")
    
    if submit_button:
        if notes_input.strip():
            raw_notes = [n.strip() for n in re.split(r'\n{2,}|\.', notes_input) if n.strip()]
            with st.spinner("🧠 Thinking... Organizing and simplifying your notes..."):
                organized = organize_notes(raw_notes)
            st.subheader("📂 Organized & Simplified Notes")
            for topic, items in organized.items():
                st.markdown(f"### {topic}")
                for note in items:
                    st.markdown(f'<div class="note-item">{note}</div>', unsafe_allow_html=True)
        else:
            st.warning("Please enter some notes first!")

elif page == "AI Assistant":
    st.header("🤖 Your AI Assistant")
    st.write("Ask a question, and I will try to answer it. This assistant is powered by a large language model.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Accept user input
    if prompt := st.chat_input("What is up?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Assistant is thinking..."):
                assistant_model = get_assistant_model()
                response = assistant_model(prompt, max_length=150, num_return_sequences=1)
                full_response = response[0]['generated_text']
            st.markdown(full_response)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})