from fastapi import APIRouter, UploadFile, File, HTTPException, FastAPI
from openai import OpenAI
from pydantic import BaseModel
import chromadb
from pypdf import PdfReader
import uuid
import os
import instructor
from pathlib import Path



UPLOAD_DIR = "upload"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app = FastAPI()

chromadb_client = chromadb.PersistentClient(
    path="./chroma_db"   )

collection = chromadb_client.get_or_create_collection("pdf_collection")

# Connect Instructor to local Ollama
client = instructor.from_provider(
    "ollama/llama3.2",
    base_url="http://localhost:11434/v1",
    mode=instructor.Mode.JSON
)

def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def split_text_into_chunks(text: str, chunk_size: int = 1000) -> list:
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks

def text_to_embeddings(text: str):
    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )
    return response.data[0].embedding

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    context = file.file.read()
    with open(file_path, "wb") as f:
        f.write(context)

    text = extract_text_from_pdf(file_path)
    chunks = split_text_into_chunks(text)

    for chunk in chunks:
        embeddings = text_to_embeddings(chunk)
        collection.add(
            documents=[chunk],
            metadatas=[{"source": file.filename}],
            ids=[str(uuid.uuid4())],
            embeddings=[embeddings]
        )

    return {"message": f"File '{file.filename}' uploaded and processed successfully."}


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question
    question_embedding = text_to_embeddings(question)
    print(f"Embedding: {question_embedding}")
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )
    print(f"Results: {results}")
    context = " ".join([doc for doc in results['documents'][0]])
    print(f"Context: {context}")
    response = client.completions.create(
        model="ollama/llama3.2",
        prompt=f"Answer the following question based on the context provided:\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:",
        max_tokens=200
    )

    answer = response.choices[0].text.strip()
    return {
        "question": question,
        "answer": answer
    }
