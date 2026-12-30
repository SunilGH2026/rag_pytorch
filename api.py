from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from rag import ingest, ask
app=FastAPI(title="PyTorch RAG")
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
@app.get("/health")
def health(): return {"ok":True}
@app.post("/ask")
def question(q:Query): return ask(q.question)
@app.post("/ingest")
async def upload(file:UploadFile=File(...)):
    name=Path(file.filename or "").name
    if not name.lower().endswith((".pdf",".txt",".md")):
        raise HTTPException(400,"PDF, TXT, MD only")
    data=await file.read(10*1024*1024+1)
    if len(data)>10*1024*1024: raise HTTPException(413,"10MB maximum")
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/name
        path.write_bytes(data)
        try: return ingest(path,name)
        except ValueError as e: raise HTTPException(400,str(e))
