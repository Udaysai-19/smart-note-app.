def organize_notes(notes):
    """
    Main function to organize notes into topics.
    Input: a list of note strings.
    Output: a dictionary with topic titles and a list of simplified notes.
    """
    if not notes:
        return {}
    
    try:
        # Create embeddings for all notes
        embeddings = model.encode(notes, convert_to_tensor=True)

        # Cluster notes into topics using community detection
        clusters = util.community_detection(embeddings, min_community_size=1)

        organized_data = {}
        for i, cluster_indices in enumerate(clusters):
            topic_notes = [notes[idx] for idx in cluster_indices]
            
            # Simplify notes and get a topic title
            simplified_notes = [simplify_text(n) for n in topic_notes]
            topic_title = get_most_common_entities(topic_notes)
            
            # If no entities were found, use a default title
            if not topic_title or topic_title == "Uncategorized":
                topic_title = f"Topic {i+1}"
            
            organized_data[topic_title] = simplified_notes
        return organized_data
    
    except Exception as e:
        # Fallback in case of any processing error
        st.error(f"An error occurred during AI processing: {e}")
        st.info("Displaying un-organized notes as a fallback.")
        
        # Return a simple, un-organized list of notes
        return {"Original Notes (Processing Failed)": notes}