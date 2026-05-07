"""FastAPI server for AgentMemory dashboard and API."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from uuid import UUID

from store.database import get_session, init_db
from store.models import Run, Learning, Book, InjectionLog
from book.generator import BookGenerator
from sdk.curator import KnowledgeCurator


app = FastAPI(
    title="AgentMemory API",
    description="API for the AgentMemory knowledge store and dashboard",
    version="0.1.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for responses
class RunResponse(BaseModel):
    id: UUID
    task_description: str
    task_class: str
    outcome: str
    tokens_used: int
    latency_ms: int
    timestamp: str
    
    class Config:
        from_attributes = True


class LearningResponse(BaseModel):
    id: UUID
    run_id: UUID
    task_class: str
    root_cause: Optional[str]
    reusable_skill: Optional[str]
    confidence: float
    promoted: bool
    archived: bool
    times_retrieved: int
    
    class Config:
        from_attributes = True


class BookResponse(BaseModel):
    task_class: str
    version: int
    content: str
    changes_summary: Optional[str]
    
    class Config:
        from_attributes = True


class DashboardStats(BaseModel):
    total_runs: int
    total_learnings: int
    promoted_learnings: int
    archived_learnings: int
    success_rate: float
    task_classes: List[str]


@app.on_event("startup")
async def startup():
    """Initialize database on startup."""
    init_db()


@app.get("/")
async def root():
    return {"message": "Welcome to AgentMemory API"}


@app.get("/api/stats", response_model=DashboardStats)
async def get_stats():
    """Get dashboard statistics."""
    with get_session() as session:
        total_runs = session.query(Run).count()
        total_learnings = session.query(Learning).count()
        promoted = session.query(Learning).filter(Learning.promoted == True).count()
        archived = session.query(Learning).filter(Learning.archived == True).count()
        
        # Calculate success rate
        successful_runs = session.query(Run).filter(Run.outcome == "success").count()
        success_rate = successful_runs / total_runs if total_runs > 0 else 0
        
        # Get unique task classes
        task_classes = session.query(Run.task_class).distinct().all()
        task_classes = [tc[0] for tc in task_classes]
        
        return DashboardStats(
            total_runs=total_runs,
            total_learnings=total_learnings,
            promoted_learnings=promoted,
            archived_learnings=archived,
            success_rate=success_rate,
            task_classes=task_classes,
        )


@app.get("/api/runs", response_model=List[RunResponse])
async def list_runs(
    limit: int = 50,
    offset: int = 0,
    task_class: Optional[str] = None,
    outcome: Optional[str] = None,
):
    """List runs with optional filtering."""
    with get_session() as session:
        query = session.query(Run)
        
        if task_class:
            query = query.filter(Run.task_class == task_class)
        if outcome:
            query = query.filter(Run.outcome == outcome)
        
        runs = query.order_by(Run.timestamp.desc()).offset(offset).limit(limit).all()
        return runs


@app.get("/api/runs/{run_id}", response_model=RunResponse)
async def get_run(run_id: UUID):
    """Get a specific run by ID."""
    with get_session() as session:
        run = session.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return run


@app.get("/api/learnings", response_model=List[LearningResponse])
async def list_learnings(
    limit: int = 50,
    offset: int = 0,
    task_class: Optional[str] = None,
    promoted: Optional[bool] = None,
):
    """List learnings with optional filtering."""
    with get_session() as session:
        query = session.query(Learning)
        
        if task_class:
            query = query.filter(Learning.task_class == task_class)
        if promoted is not None:
            query = query.filter(Learning.promoted == promoted)
        
        learnings = query.order_by(
            Learning.promoted.desc(),
            Learning.confidence.desc(),
        ).offset(offset).limit(limit).all()
        
        return learnings


@app.get("/api/books/{task_class}", response_model=BookResponse)
async def get_book(task_class: str, version: Optional[int] = None):
    """Get The Book for a task class."""
    generator = BookGenerator()
    
    with get_session() as session:
        book = generator.get_book(task_class, version, session)
        
        if not book:
            raise HTTPException(status_code=404, detail="Book not found")
        
        return BookResponse(
            task_class=book.task_class,
            version=book.version,
            content=book.content,
            changes_summary=book.changes_summary,
        )


@app.post("/api/books/{task_class}/generate")
async def generate_book(task_class: str):
    """Generate a new version of The Book for a task class."""
    generator = BookGenerator()
    
    with get_session() as session:
        try:
            book = generator.generate_book(task_class, session)
            return {
                "message": "Book generated successfully",
                "task_class": book.task_class,
                "version": book.version,
            }
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/task-classes")
async def list_task_classes():
    """List all unique task classes."""
    with get_session() as session:
        task_classes = session.query(Run.task_class).distinct().all()
        return {"task_classes": [tc[0] for tc in task_classes]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
