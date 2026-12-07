import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from app.core.config import settings

def run_ingestion():
    if not os.path.exists(settings.DOCS_DIR):
        os.makedirs(settings.DOCS_DIR)
        print(f"Pasta '{settings.DOCS_DIR}' criada. Adicione seus manuais lá e rode novamente.")
        return

    print("Carregando documentos...")
    pdf_loader = DirectoryLoader(settings.DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    txt_loader = DirectoryLoader(settings.DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    md_loader = DirectoryLoader(settings.DOCS_DIR, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})

    docs = pdf_loader.load() + txt_loader.load() + md_loader.load()

    if not docs:
        print("Nenhum documento (.pdf, .txt, .md) encontrado na pasta docs/.")
        return

    print(f"{len(docs)} páginas/arquivos carregados. Dividindo em blocos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    print("Gerando embeddings e salvando no ChromaDB...")
    embeddings = OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL
    )

    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=settings.CHROMA_DIR
    )
    print("Ingestão concluída com sucesso!")

if __name__ == "__main__":
    run_ingestion()
