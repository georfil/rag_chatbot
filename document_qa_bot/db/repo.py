from .db import get_session          
from .models import Document
from sqlmodel import select

class DocumentRepo:

    def add(self, doc: Document):
        """Add a new Document record (metadata) to the database."""
        with get_session() as s:
            s.add(doc)

    def delete(self, doc_id: str):
        """Delete a Document record from the database by its ID."""
        with get_session() as s:
            doc = s.get(Document, doc_id)
            if doc:
                s.delete(doc)

    def get_all(self) -> list[Document]:
        """Return all Document records from the database."""
        with get_session() as s:
            result = list(s.exec(select(Document)).all())
            return result
