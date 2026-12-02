"""app/api/routes_memory.py — User memory/preferences endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import crud
from app.schemas.recommend import PreferenceRequest
from app.services.guardrails import redact

router = APIRouter()


@router.post("/memory/preferences")
def save_preference(req: PreferenceRequest, db: Session = Depends(get_db)):
    pref = crud.upsert_preference(
        db,
        user_id=req.user_id,
        pref_type=req.preference_type,
        pref_value=redact(req.preference_value),
        session_id=req.session_id,
    )
    return {"status": "ok", "id": pref.id}


@router.get("/memory/preferences/{user_id}")
def get_preferences(user_id: str, db: Session = Depends(get_db)):
    prefs = crud.get_user_preferences(db, user_id)
    return [
        {
            "id": p.id,
            "preference_type": p.preference_type,
            "preference_value": p.preference_value,
            "created_at": p.created_at.isoformat(),
        }
        for p in prefs
    ]


@router.delete("/memory/preferences/{pref_id}")
def delete_preference(pref_id: str, db: Session = Depends(get_db)):
    crud.delete_preference(db, pref_id)
    return {"status": "ok"}
