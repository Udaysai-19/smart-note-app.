import spacy
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import re
from collections import Counter
import streamlit as st

@st.cache_resource
def load_models():
    try:
        nlp = spacy.load("en_core_web_lg")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        return nlp, model, summarizer
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure you've run 'python -m spacy download en_core_web_lg'")
        st.stop()

nlp, model, summarizer = load_models()

def simplify_text(text, max_len=60, min_len=20):
    if len(text.split()) < 25:
        return text
    try:
        summary = summarizer(text, max_length=max_len, min_length=min_len, do_sample=False)
        return summary[0]["summary_text"]
    except Exception:
        return " ".join(text.split()[:max_len//4]) + "..."

def get_most_common_entities(notes):
    entities = []
    for note in notes:
        doc = nlp(note)
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PERSON", "GPE", "PRODUCT"]:
                entities.append(ent.text)
    if not entities:
        return "Uncategorized"
    common_entities = [ent for ent, count in Counter(entities).most_common(3)]
    return ", ".join(common_entities)

def organize_notes(notes):
    if not notes:
        return {}
    embeddings = model.encode(notes, convert_to_tensor=True)
    clusters = util.community_detection(embeddings, min_community_size=1)
    organized_data = {}
    for i, cluster_indices in enumerate(clusters):
        topic_notes = [notes[idx] for idx in cluster_indices]
        simplified_notes = [simplify_text(n) for n in topic_notes]
        topic_title = get_most_common_entities(topic_notes)
        if topic_title == "Uncategorized":
            topic_title = f"Topic {i+1}"
        organized_data[topic_title] = simplified_notes
    return organized_data