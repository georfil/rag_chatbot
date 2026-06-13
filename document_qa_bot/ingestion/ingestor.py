from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from langchain_chroma import Chroma
import uuid

from ..config import get_config
from ..db.repo import DocumentRepo
from ..db.models import Document

class DocumentIngestor:

    LOADERS_DICT = {
        ".pdf":  PyPDFLoader,
        ".txt":  TextLoader,
        ".docx": Docx2txtLoader
    }

    def __init__(self, vectorstore: Chroma) -> None:
        """Store the vector store reference and initialize the SQL document repository."""
        self.vectorstore  = vectorstore
        self.doc_repo = DocumentRepo()

    def ingest(self, file: Path):
        """Load, chunk, and store a document in both the vector store and SQL database.

        Raises:
            ValueError: If the file format is unsupported or no content could be extracted.
        """
        config = get_config()

       # Duplicate detection — skip if this file is already in the DB
        existing = self.vectorstore._collection.get(
            where={"source": file.name}, limit=1
        )
        if existing["ids"]:
            raise ValueError(f"**{file.name}** is already in the knowledge base.")
        

        # -- Load File -- 
        docs = self._load(file)
        if not docs:
            raise ValueError(f"No content extracted from: {file.name}")
     
        # -- Split file into chunks --
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "."],
            chunk_overlap = config.chunk_overlap,
            chunk_size = config.chunk_size
        )

        chunks = splitter.split_documents(docs)

        doc_id = str(uuid.uuid4()) #unique identider for docs

        # -- add normalised filename in metadata
        for chunk in chunks:
            chunk.metadata["source"] = file.name
            chunk.metadata["doc_id"] = doc_id

        # -- create the Document object --
        doc = Document(
            doc_id=doc_id,
            name=file.name,
            size=file.stat().st_size / 1024**2,
            suffix=file.suffix,
            chunks=len(chunks),
        )

        # -- Upload file and chunks --
        self.vectorstore.add_documents(chunks)

        try:
            self.doc_repo.add(doc)
        except Exception:
            # sql failed after chroma succeeded —> roll back chroma manually
            self.vectorstore.delete(where={"doc_id": doc_id})
            raise

    def list_documents(self) -> list[Document]:
        """Return all ingested documents from the SQL database."""
        return self.doc_repo.get_all()

    def remove_document(self, doc_id: str):
        """Removes a document both from sql db and vector db"""
        self.doc_repo.delete(doc_id)
        self.vectorstore.delete(where={"doc_id":doc_id})

    def _load(self, file: Path):
        """Load a file using the appropriate loader based on its extension.

        Returns:
            A list of LangChain Document objects, one per page or section depending on the loader.

        Raises:
            ValueError: If the file extension is not supported.
        """
        file_extension = file.suffix.lower()
        loader = self.LOADERS_DICT.get(file_extension, None)

        if not loader:
            raise ValueError(f"Unsupported format: {file_extension}")

        try:
            return loader(file).load()
        except RuntimeError:
            return None