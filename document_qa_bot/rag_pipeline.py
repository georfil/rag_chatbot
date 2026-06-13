from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI


from pathlib import Path

from .config import get_config
from .ingestion.ingestor import DocumentIngestor
from .generation.chain_builder import ChainBuilder
from .retreival.retreiver import Retriever, LocalReranker
from langchain_cohere import CohereRerank

class RAGPipeline:

    def __init__(self) -> None:
        """Initialize the LLM, embeddings, vector store, reranker, and all pipeline components."""
        config = get_config()

        self.llm = ChatOpenAI(
            model= config.llm_model,
            temperature=config.temperature,
            streaming=True
        )

        self.embeddings = OpenAIEmbeddings(model=config.embedding_model)
        self.vectorstore = Chroma(
            collection_name="documents",
            embedding_function=self.embeddings,
            persist_directory=str(config.chroma_db_path),            
        )

        self.compressor = CohereRerank(model=config.rerank_model, top_n=config.k_docs_after_ranking)
        self._fallback_compressor = LocalReranker(model_name=config.fallback_local_rerank_model, top_n=config.k_docs_after_ranking)
        
         # ── Components ───────────────────────────────────────────
        self.ingestor = DocumentIngestor(self.vectorstore)
        self.retriever = Retriever(self.vectorstore, self.compressor, self._fallback_compressor)
        self.chat_manager = ChainBuilder(self.llm, self.vectorstore, self.retriever)

    def ingest(self, file: Path):
        """Parse and chunk a file, store it in the vector store and SQL database."""
        result = self.ingestor.ingest(file)
        self.retriever.invalidate()
        return result

    def respond(self, question: str, history):
        """Stream the answer to a question using the chat manager, grounded in retrieved documents."""
        return self.chat_manager.respond(question, history)

    def list_documents(self):
        """Return all ingested documents from the SQL database."""
        return self.ingestor.list_documents()

    def remove_document(self, doc_id: str):
        """Remove a document from the vector store and SQL database."""
        self.ingestor.remove_document(doc_id)
        self.retriever.invalidate()

    def set_temperature(self, temp: float):
        """Update LLM temperature."""
        self.llm.temperature = temp

    def get_allowed_documents(self) -> list[str]:
        return list(self.ingestor.LOADERS_DICT.keys())
