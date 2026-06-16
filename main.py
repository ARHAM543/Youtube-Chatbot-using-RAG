"""
YouTube Chatbot using Generative AI
====================================
Fetches a YouTube video's transcript, splits it into chunks,
embeds them with HuggingFace, stores in FAISS, and answers
questions about the video using Groq (LLaMA 3.3 70B).
"""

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

# ── Initialize LLM ──────────────────────────────────────────────────
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

# ── Fetch YouTube transcript ────────────────────────────────────────
video_id = "Gfr50f6ZBvo"  # only the ID, not full URL

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_data = ytt_api.fetch(video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join(snippet.text for snippet in transcript_data.snippets)
    print(f"✅ Transcript fetched ({len(transcript)} characters)")

except TranscriptsDisabled:
    print("❌ No captions available for this video.")
    exit(1)

# ── Split transcript into chunks ────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_text(transcript)
print(f"✅ Split into {len(chunks)} chunks")

# ── Create embeddings & vector store ────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(chunks, embeddings)
print("✅ Vector store created")

# ── Set up RAG prompt ───────────────────────────────────────────────
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based on the following YouTube video transcript.

Context:
{context}

Question: {question}

Answer the question based only on the provided context. If the answer is not in the context, say "I don't have enough information from the video to answer that."
"""
)

# ── Chat loop ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  🎬 YouTube Video Chatbot")
print("  Ask anything about the video! Type 'quit' to exit.")
print("=" * 60 + "\n")

while True:
    question = input("You: ").strip()
    if not question:
        continue
    if question.lower() in ("quit", "exit", "q"):
        print("👋 Goodbye!")
        break

    # Retrieve relevant chunks
    docs = vectorstore.similarity_search(question, k=4)
    context = "\n\n".join(doc.page_content for doc in docs)

    # Format prompt and get response
    formatted_prompt = prompt_template.format(context=context, question=question)
    response = model.invoke(formatted_prompt)

    print(f"\n🤖 Bot: {response.content}\n")
