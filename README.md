# RAG using Transformers + PyTorch (no Ollama)

Local educational project. PDF/TXT/MD -> Sentence Transformers -> PostgreSQL pgvector -> retrieval -> PyTorch causal LM -> answer.

## Windows PowerShell

1. Install Python 3.11, Docker Desktop with virtualization enabled, and ensure Docker is running.
2. Extract ZIP, open the `rag_pytorch` folder in VS Code.
3. Run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d
python cli.py init
python cli.py ingest knowledge.txt
python cli.py ask "How many annual leave days do employees receive?"
```

First run downloads the embedding and generation models from Hugging Face. If Docker is blocked, use an existing PostgreSQL server with pgvector and update DATABASE_URL in .env.

## API and Streamlit UI

In terminal one:
```powershell
uvicorn api:app --reload
```
In terminal two:
```powershell
streamlit run ui.py
```
Open http://127.0.0.1:8000/docs for API testing.

## Notes
- Generator defaults to Qwen/Qwen2.5-0.5B-Instruct, running through `AutoModelForCausalLM` and PyTorch. CUDA is used if available; CPU is supported but may be slow.
- Embeddings use all-MiniLM-L6-v2 (384 dimensions); do not swap to another dimension without changing database schema.
- No Ollama service is needed.
- This is a demo without access control, authentication, OCR, or guaranteed prompt-injection protection. Do not expose publicly or ingest confidential data.
- Sources are retrieved passages, not verified citations. Review generated answers against original text.
- Kafka, Spark and Airflow can be integrated in a later iteration.

References: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct ; https://huggingface.co/docs/transformers/pipeline_tutorial ; https://github.com/pgvector/pgvector
