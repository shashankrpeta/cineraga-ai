#!/usr/bin/env python3
"""scripts/init_db.py — Create all database tables."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db.database import init_db, engine
from app.db.models import Base
from app.utils.logging import get_logger

logger = get_logger("init_db")


def main():
    logger.info("Initializing database...")
    init_db()
    logger.info("All tables created successfully.")
    tables = list(Base.metadata.tables.keys())
    logger.info(f"Tables: {tables}")


if __name__ == "__main__":
    main()
