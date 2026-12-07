from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router

app = FastAPI(
    title="ERP Assistant API",
    description="Assistente virtual de suporte e onboarding para usuários do ERP.",
    version="1.0.0"
)

# Libera o CORS para que o frontend do seu ERP possa consumir a API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, restrinja para o domínio do seu ERP
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
