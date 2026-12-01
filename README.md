# StudyMate — AI PDF Learning Assistant

StudyMate helps students explore their study materials by asking questions about uploaded PDFs and receiving answers grounded in the documents.

## Features

- Upload PDF study materials
- Build a searchable index from document content
- Ask questions in natural language
- Review answers with source references
- Use a lightweight Gradio interface

## Tech stack

- Python
- Gradio
- LangChain
- FAISS or Chroma for vector search
- OpenAI or Hugging Face embeddings

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/shathakshari2610/StudyMate_HackOps.git
cd StudyMate_HackOps
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your model provider

If the app is configured to use OpenAI, set `OPENAI_API_KEY` in your local environment or in a local `.env` file if the app loads one. Never commit API keys or other secrets to GitHub.

### 5. Start the app

```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser if Gradio does not open it automatically.

## Project files

```text
StudyMate_HackOps/
├── app.py
├── requirements.txt
└── README.md
```

## Project context

StudyMate was built at the CognitiveX Hackathon as an AI-powered learning assistant to make it easier for students to find and understand information in their study documents.

