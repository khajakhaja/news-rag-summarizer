import streamlit as st
from newspaper import Article
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page config
st.set_page_config(page_title="News Summarizer", page_icon="📰")

# Title
st.title("📰 AI News Summarizer (RAG)")
st.write("Paste a news article URL and get clean bullet summaries 🚀")

# Load models
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    return embed_model, tokenizer, model

embed_model, tokenizer, model = load_models()

# Input
url = st.text_input("🔗 Enter News URL")

# Functions
def chunk_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def retrieve(query, chunks, index):
    query_embedding = embed_model.encode([query])
    _, indices = index.search(query_embedding, 1)
    return [chunks[i] for i in indices[0]]

# Button
if st.button("✨ Summarize"):
    if not url:
        st.warning("Please enter a valid URL")
    else:
        with st.spinner("Processing... ⏳"):
            try:
                # Extract article
                article = Article(url)
                article.download()
                article.parse()
                text = article.text

                if len(text.strip()) == 0:
                    st.error("Could not extract article. Try another URL.")
                else:
                    # Chunking
                    chunks = chunk_text(text)

                    # Embeddings + FAISS
                    embeddings = embed_model.encode(chunks)
                    index = faiss.IndexFlatL2(embeddings.shape[1])
                    index.add(np.array(embeddings))

                    # Retrieval
                    retrieved_docs = retrieve("Summarize the news", chunks, index)
                    combined_text = " ".join(retrieved_docs)

                    # Prompt
                    input_text = f"""
                    You are a professional news summarizer.

                    Summarize the following news into bullet points.

                    Rules:
                    - Give 4-6 bullet points
                    - Keep it simple and clear
                    - Focus on key events and outcomes

                    News:
                    {combined_text}
                    """

                    inputs = tokenizer(input_text, return_tensors="pt", truncation=True)

                    outputs = model.generate(
                        **inputs,
                        max_length=200,
                        num_beams=4,
                        early_stopping=True
                    )

                    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

                    # Display Output (NO replace used)
                    st.markdown("## 🧾 Key Points")

                    for line in summary.split("\n"):
                        clean = line.strip()
                        if len(clean) > 10:
                            st.markdown(f"- {clean}")

            except Exception as e:
                st.error(f"Error: {e}")