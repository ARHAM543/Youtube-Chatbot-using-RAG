import streamlit as st
import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Load environment variables ──────────────────────────────────────
load_dotenv()

# ── Setup Streamlit Page ──────────────────────────────────────────
st.set_page_config(page_title="YouTube Chatbot", page_icon="🎬", layout="centered")
st.title("🎬 YouTube Video Chatbot")

# ── Cached Resources ──────────────────────────────────────────────
@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
    )

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def process_video(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_data = ytt_api.fetch(video_id, languages=["en"])
        
        # Flatten transcript
        transcript = " ".join(snippet.text for snippet in transcript_data.snippets)
        
        # Split text
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(transcript)
        
        # Create vectorstore
        embeddings = load_embeddings()
        vectorstore = FAISS.from_texts(chunks, embeddings)
        return vectorstore, None
    except TranscriptsDisabled:
        return None, "No captions available for this video."
    except Exception as e:
        return None, f"Error fetching transcript: {str(e)}"

# ── Initialize LLM & Prompt ───────────────────────────────────────
model = load_llm()
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based on the following YouTube video transcript.

Context:
{context}

Question: {question}

Answer the question based only on the provided context. If the answer is not in the context, say "I don't have enough information from the video to answer that."
"""
)

# ── Sidebar Setup ─────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    video_id_input = st.text_input("Enter YouTube Video ID:", placeholder="e.g. Gfr50f6ZBvo")
    
    if video_id_input:
        if "video_id" not in st.session_state or st.session_state.video_id != video_id_input:
            st.session_state.video_id = video_id_input
            st.session_state.vectorstore = None
            st.session_state.messages = []  # Clear chat history on new video
            
        with st.spinner("Processing video..."):
            vectorstore, error = process_video(video_id_input)
            if error:
                st.error(error)
            else:
                st.session_state.vectorstore = vectorstore
                st.success("✅ Video processed! You can now chat.")
    else:
        st.info("👈 Please enter a Video ID to get started.")

# ── Chat Interface ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about the video..."):
    if not video_id_input or not st.session_state.get("vectorstore"):
        st.warning("Please enter a valid Video ID and wait for processing before chatting.")
    else:
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        vectorstore = st.session_state.vectorstore
        docs = vectorstore.similarity_search(prompt, k=4)
        context = "\n\n".join(doc.page_content for doc in docs)
        
        formatted_prompt = prompt_template.format(context=context, question=prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = model.invoke(formatted_prompt)
                st.markdown(response.content)
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response.content})
