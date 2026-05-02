
import os, tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=GROQ_KEY)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def build_vector_store(pdf_bytes, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(pdf_bytes)
        tmp_path = f.name
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    store = FAISS.from_documents(chunks, embeddings)
    os.unlink(tmp_path)
    return store, len(chunks)

def ask_question(store, question, history=[], language="English"):
    docs = store.similarity_search(question, k=4)
    context = "\n\n".join([d.page_content for d in docs])
    sources = list(set([f"Page {d.metadata.get('page', 0)+1}" for d in docs]))
    lang_instruction = "Answer in Urdu language." if language == "Urdu" else ""
    system = f"""You are a helpful study assistant for Pakistani university students.
Answer ONLY from the provided context. Be clear and concise. {lang_instruction}
Context: {context}"""
    messages = [{"role": "system", "content": system}]
    messages += history[-6:]
    messages.append({"role": "user", "content": question})
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages, max_tokens=600
    )
    return response.choices[0].message.content, sources

def generate_quiz(store, topic):
    docs = store.similarity_search(topic, k=3)
    context = "\n".join([d.page_content for d in docs])
    prompt = f"""Create 5 multiple choice questions from this text.
Format: Q1. [question] A)[opt] B)[opt] C)[opt] D)[opt] Answer: [letter]
Text: {context}"""
    r = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}], max_tokens=700
    )
    return r.choices[0].message.content
