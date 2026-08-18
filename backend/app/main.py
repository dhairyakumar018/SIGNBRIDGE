"""
SignBridge AI — FastAPI Application

Main application entry point.
Configures CORS, mounts routers, loads AI model on startup.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logger import logger
from app.api import health, model, predict, websocket
from app.services.model_manager import model_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle — load model on startup, cleanup on shutdown."""
    logger.info("=" * 60)
    logger.info("  SignBridge AI — Starting up")
    logger.info("=" * 60)
    logger.info(f"  Environment: {settings.app_env}")
    logger.info(f"  Demo Mode:   {settings.demo_mode}")
    logger.info(f"  Model:       {settings.model_name}")
    logger.info(f"  Sequence:    {settings.sequence_length} frames")
    logger.info(f"  Features:    {settings.total_features} per frame")
    logger.info(f"  Confidence:  {settings.confidence_threshold}")
    logger.info("=" * 60)

    # Load AI model (or enter demo mode)
    model_manager.load_model()

    yield

    # Cleanup
    logger.info("SignBridge AI — Shutting down")


# Create FastAPI app
app = FastAPI(
    title="SignBridge AI",
    description="Real-time Indian Sign Language recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(health.router)
app.include_router(model.router)
app.include_router(predict.router)
app.include_router(websocket.router)


@app.get("/")
async def root():
    """API root — basic info."""
    return {
        "name": "SignBridge AI",
        "version": "1.0.0",
        "description": "Real-time Indian Sign Language recognition",
        "docs": "/docs",
        "health": "/health",
    }
