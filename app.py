from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from rag_pipeline import RAGPipeline

app = FastAPI()
templates = Jinja2Templates(directory="templates")

rag = None

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request,              
        "index.html",         
        {"request": request}  
    )

@app.post("/load")
def load_url(url: str = Form(...)):
    global rag
    rag = RAGPipeline(url)
    return {"message": "Documents loaded successfully!"}

@app.post("/chat")
def chat(query: str = Form(...)):
    if rag is None:
        return {"response": "Please load a URL first."}

    response = rag.query(query)
    return {"response": response}

