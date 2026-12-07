from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.rag_service import rag_service

router = APIRouter()

class ChatRequest(BaseModel):
    session_id: str
    pergunta: str
    tela_atual: str = "Tela Inicial"

class ChatResponse(BaseModel):
    resposta: str

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        resposta = rag_service.ask(
            question=req.pergunta,
            session_id=req.session_id,
            current_screen=req.tela_atual
        )
        return ChatResponse(resposta=resposta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    return {"status": "ok"}
