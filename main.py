#!/usr/bin/env python3
"""
AI Chatbot with RAG - Main Application
A production-ready RAG-based chatbot using FastAPI and OpenAI.
"""

import os
import uuid
import shutil
from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Configuration
UPLOAD_DIR = Path("uploads")
CHROMA_DIR = Path("chroma_db")
UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# Initialize FastAPI app
app = FastAPI(
    title="AI Chatbot with RAG",
    description="Intelligent document-based chatbot using RAG",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
vector_store = None
conversation_chain = None
memory = None

# Pydantic models
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sources: List[str]
    session_id: str

class DocumentInfo(BaseModel):
    id: str
    filename: str
    size: int
    uploaded_at: str


def init_chain():
    """Initialize the RAG chain with OpenAI."""
    global vector_store, conversation_chain, memory

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key
    )

    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=api_key
    )

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        return_source_documents=True
    )


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG chain on startup."""
    try:
        init_chain()
        print("✅ RAG chain initialized successfully")
    except Exception as e:
        print(f"⚠️ Warning: Could not initialize RAG chain: {e}")
        print("Please set OPENAI_API_KEY and restart")


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page."""
    html_content = Path("static/index.html").read_text()
    return HTMLResponse(content=html_content)


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document."""
    global vector_store

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    # Validate file type
    allowed_extensions = {'.pdf', '.txt', '.docx'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed: {allowed_extensions}"
        )

    # Save file
    doc_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load and process document
    try:
        if file_ext == '.pdf':
            loader = PyPDFLoader(str(file_path))
        elif file_ext == '.txt':
            loader = TextLoader(str(file_path))
        else:
            # For docx, convert to text first
            raise HTTPException(status_code=400, detail="DOCX support coming soon")

        documents = loader.load()

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(documents)

        # Add to vector store
        if vector_store is None:
            raise HTTPException(status_code=500, detail="Vector store not initialized")

        vector_store.add_documents(chunks)
        vector_store.persist()

        return JSONResponse(content={
            "status": "success",
            "message": f"Document '{file.filename}' processed successfully",
            "document_id": doc_id,
            "chunks_processed": len(chunks)
        })

    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the chatbot."""
    if conversation_chain is None:
        raise HTTPException(
            status_code=503, 
            detail="Chatbot not initialized. Please set OPENAI_API_KEY."
        )

    try:
        result = conversation_chain({"question": request.message})

        # Extract source documents
        sources = []
        if "source_documents" in result:
            for doc in result["source_documents"]:
                source = doc.metadata.get("source", "Unknown")
                if source not in sources:
                    sources.append(source)

        return ChatResponse(
            response=result["answer"],
            sources=sources[:3],  # Limit to top 3 sources
            session_id=request.session_id or str(uuid.uuid4())
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    documents = []
    for file_path in UPLOAD_DIR.iterdir():
        if file_path.is_file():
            doc_id = file_path.name.split('_')[0]
            documents.append({
                "id": doc_id,
                "filename": '_'.join(file_path.name.split('_')[1:]),
                "size": file_path.stat().st_size,
                "uploaded_at": file_path.stat().st_ctime
            })
    return {"documents": documents}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document."""
    for file_path in UPLOAD_DIR.iterdir():
        if file_path.name.startswith(doc_id):
            file_path.unlink()
            return {"status": "success", "message": "Document deleted"}

    raise HTTPException(status_code=404, detail="Document not found")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "vector_store_initialized": vector_store is not None,
        "uploads_count": len(list(UPLOAD_DIR.iterdir()))
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
