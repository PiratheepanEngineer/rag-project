
from dotenv import load_dotenv

load_dotenv()

# Load the text document from the documents folder
from pathlib import Path
from langchain_core.documents import Document

document_path = Path(__file__).parent / "documents" / "HRPolicy.txt"
documents = [
    Document(
        page_content=document_path.read_text(encoding="utf-8"),
        metadata={"source": str(document_path)},
    )
]

# Split the documents into smaller chunks using RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# Create embeddings using Ollama
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Create a Chroma vector store from the documents and embeddings
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=docs, 
    embedding=embeddings,
    collection_name="source_aware_rag_ollama",
    persist_directory="./ollama_chroma_db")


# Simalarity search using the vector store
query = "What is the main topic of the document?"   
retrieved_docs = vectorstore.similarity_search(query, k=3)

# build context from the retrieved documents
context_text = ""
sources = []
for i, doc in enumerate(retrieved_docs):
    page = doc.metadata.get("page", "N/A")
    source = doc.metadata.get("source", "PDF")
    context_text += f"\n chunk {i+1}: \n{doc.page_content}\n"


sources.append(
    {
        "chunk": i+1,
        "source": source,
        "page": page,
        "content": doc.page_content
    }
)

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGroq(model="llama-3.3-70b-versatile")

promptTemplate = PromptTemplate(
    template="""
        Answer the question only usings the context below. Also Provide Actual Chunk during retrieval
        along with page number of the document where i can find that chunk
        Context: {context}
        Question: {question}

"""     )

parser = StrOutputParser()
chain = promptTemplate | llm | parser

answer = chain.invoke({
    "context": context_text,    
    "question": query
    })


print(answer)
