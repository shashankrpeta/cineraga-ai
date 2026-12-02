"""app/api/routes_feedback.py — User feedback endpoint."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.schemas.recommend import FeedbackRequest
from app.services.guardrails import redact

router = APIRouter()


@router.post("/feedback")
def submit_feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    crud.create_feedback(
        db,
        session_id=req.session_id,
        movie_id=req.movie_id,
        feedback_type=req.feedback_type,
        query=redact(req.query or ""),
        user_id=req.user_id,
    )
    return {"status": "ok"}
