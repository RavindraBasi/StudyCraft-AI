from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import CORS_ORIGINS, STORAGE_DIR, UPLOAD_DIR
from app.core.database import Base, engine
from app.core.migrations import run_phase2a_migrations

# Ensure storage directory exists, initialize database tables, and run safe additive migrations
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
Base.metadata.create_all(bind=engine)
run_phase2a_migrations(engine, UPLOAD_DIR)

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

