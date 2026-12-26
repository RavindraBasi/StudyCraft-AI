from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import CORS_ORIGINS, STORAGE_DIR
from app.core.database import Base, engine

# Ensure storage directory exists and initialize database tables
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AI Study Assistant API",
    description="Backend API for PDF uploading, page text extraction, semantic search, diagram extraction, and exam note generation.",
    version="1.0.0",
)

# Enable CORS for configured frontend origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for extracted images
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")

app.include_router(api_router)


@app.get("/")
def root():
    return {"message": "AI Study Assistant API is running", "status": "online"}


@app.get("/api/health")
def health():
    return {"message": "AI Study Assistant API is running", "status": "online"}

