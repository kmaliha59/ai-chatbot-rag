# 🤖 AI Chatbot with RAG

A production-ready AI chatbot built with **Retrieval Augmented Generation (RAG)** using Python, FastAPI, and OpenAI. This chatbot can answer questions based on your uploaded documents (PDFs, text files, etc.).

## ✨ Features

- 📄 **Document Upload**: Upload PDFs, TXT, DOCX files
- 🔍 **Semantic Search**: Uses vector embeddings for accurate retrieval
- 🤖 **AI-Powered Responses**: GPT-4o-mini for intelligent answers
- 💾 **Persistent Storage**: ChromaDB for vector storage
- 🌐 **REST API**: FastAPI backend with async support
- 🎨 **Modern UI**: Clean HTML/CSS/JS frontend
- 🔐 **Rate Limiting**: Built-in API protection

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python, FastAPI |
| AI/ML | OpenAI GPT-4o-mini, LangChain |
| Vector DB | ChromaDB |
| Embeddings | OpenAI text-embedding-3-small |
| Frontend | HTML5, CSS3, Vanilla JS |
| Deployment | Docker, Docker Compose |

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- OpenAI API Key

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-chatbot-rag.git
cd ai-chatbot-rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="your-api-key-here"

# Run the application
python main.py
```

The API will be available at `http://localhost:8000`

### Docker Deployment

```bash
docker-compose up -d
```

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload` | POST | Upload documents |
| `/chat` | POST | Send message to chatbot |
| `/documents` | GET | List uploaded documents |
| `/documents/{id}` | DELETE | Remove a document |

## 📸 Screenshots

![Chat Interface](docs/screenshot.png)

## 🧪 Testing

```bash
pytest tests/
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file

## 🙏 Acknowledgments

- Built with Maliha using LangChain and OpenAI
- Inspired by modern RAG architectures
