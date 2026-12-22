# PageWhisper – AI-Powered Document Intelligence Assistant

**Where every page has a story to tell.**

PageWhisper is an AI-powered document intelligence assistant that allows users to interact with PDF documents through natural language conversations. It uses Retrieval-Augmented Generation (RAG), Google Gemini and FAISS to retrieve relevant information from uploaded documents and generate context-aware answers with source references.

Instead of manually searching through lengthy documents, users can simply upload their PDFs and ask questions to understand their content.

## Features

- **PDF Upload:** Upload and interact with PDF documents.
- **Text Extraction:** Extract document content using PyMuPDF.
- **Intelligent Chunking:** Split extracted text into meaningful chunks for efficient retrieval.
- **Semantic Embeddings:** Generate text embeddings using Google's Gemini embedding model.
- **Vector Search:** Store and retrieve relevant document chunks using FAISS.
- **AI-Powered Question Answering:** Generate contextual responses using Google Gemini.
- **Context-Aware Retrieval:** Retrieve relevant passages before generating answers.
- **Source References:** Provide document-based answers with supporting source information.
- **Interactive Interface:** Chat with documents through a Streamlit application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Large Language Model | Google Gemini |
| Embedding Model | Gemini Embedding |
| PDF Processing | PyMuPDF |
| Vector Database | FAISS |
| Numerical Computing | NumPy |
| Environment Management | Python-dotenv |
| Version Control | Git and GitHub |

## System Architecture

PageWhisper follows a Retrieval-Augmented Generation (RAG) architecture.

```text
             PDF Documents
                   |
                   v
           PDF Text Extraction
                (PyMuPDF)
                   |
                   v
             Text Chunking
                   |
                   v
          Gemini Embeddings
                   |
                   v
             FAISS Index
                   |
                   |
          User Question
                   |
                   v
          Query Embedding
                   |
                   v
         Semantic Retrieval
                   |
                   v
       Relevant Document Chunks
                   |
                   v
          Google Gemini LLM
                   |
                   v
          Contextual Answer
                   |
                   v
          Source References
```

## Project Structure

```text
PageWhisper/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── list_models.py
├── test.py
│
├── .streamlit/
│   └── config.toml
│
└── utils/
    ├── __init__.py
    ├── chunking.py
    ├── config.py
    ├── embeddings.py
    ├── emmbeddings.py
    ├── formatter.py
    ├── helper.py
    ├── llm.py
    ├── pdf_loader.py
    ├── prompt_builder.py
    ├── rag_engine.py
    ├── styles.py
    └── vectordb.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/theebikasri/PageWhisper.git
cd PageWhisper
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Create a `.env` file in the project root directory.

Add your Google Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Note:** Never upload your actual `.env` file or API key to GitHub.

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal to access PageWhisper.

## How It Works

1. Upload your PDF document through the application.
2. PageWhisper extracts the text from the document.
3. The extracted text is divided into smaller chunks.
4. Gemini generates embeddings for the document chunks.
5. FAISS stores the embeddings and enables semantic retrieval.
6. Enter a question about your document.
7. The question is converted into an embedding.
8. FAISS retrieves the most relevant document passages.
9. Gemini generates an answer using the retrieved context.
10. The application displays the response with supporting document references.

## Future Enhancements

- Support for additional document formats such as DOCX and TXT.
- Advanced multi-document reasoning.
- Research paper comparison and analysis.
- Automatic document summarization.
- Persistent conversation history.
- Improved citation verification.
- Enhanced document management.

## Security

- API credentials are stored in environment variables.
- Sensitive configuration files are excluded from version control.
- Uploaded documents and local vector data should not be committed to the public repository.

---

*PageWhisper – Making document understanding smarter, simpler and conversational.*
