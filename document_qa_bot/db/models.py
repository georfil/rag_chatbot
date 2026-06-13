from sqlmodel import SQLModel, Field

class Document(SQLModel, table=True):
    """SQLModel table representing an ingested document and its metadata."""
    doc_id: str = Field(primary_key=True)
    name: str
    size: float
    suffix: str
    chunks: int | None = None
