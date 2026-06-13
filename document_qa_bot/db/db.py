from sqlmodel import create_engine, Session
from sqlmodel import SQLModel
from contextlib import contextmanager
from document_qa_bot.db.models import Document 
from ..config import get_config


DATABASE_URL = get_config().sqllite_url 

engine = create_engine(DATABASE_URL)
SQLModel.metadata.create_all(engine)

@contextmanager
def get_session():
    """Yield a SQLModel session with automatic commit on success and rollback on error."""
    with Session(engine, expire_on_commit=False) as s:
        try:
            yield s
            s.commit()          
        except Exception:
            s.rollback()        
            raise