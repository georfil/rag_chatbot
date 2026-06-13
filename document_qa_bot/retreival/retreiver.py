from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_cohere import CohereRerank
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents.compressor import BaseDocumentCompressor

from typing import Any, Sequence, Optional
from pydantic import PrivateAttr

from ..config import get_config


class LocalReranker(BaseDocumentCompressor):
    model_name: str
    top_n: int
    _model: Optional[HuggingFaceCrossEncoder] = PrivateAttr(default=None)

    def _get_model(self) -> HuggingFaceCrossEncoder:
        """Return the cross-encoder model, loading it from HuggingFace on first call."""
        if self._model is None:
            self._model = HuggingFaceCrossEncoder(model_name=self.model_name)
        return self._model
    
    def compress_documents(self, documents: Sequence[Document], query: str, callbacks: Optional[Any] = None) -> Sequence[Document]:
        """Score and rerank documents using a local cross-encoder, returning the top_n results."""
        pairs = [(query, d.page_content) for d in documents]
        scores = self._get_model().score(pairs)
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:self.top_n]]
        


class Retriever:

    def __init__(self, vectorstore: Chroma, compressor: CohereRerank, fallback_compressor: LocalReranker) -> None:
        """Set up the dense retriever and initialise lazy-loaded BM25, hybrid, and reranking pipeline.

        Args:
            vectorstore: Chroma vector store used for dense retrieval.
            compressor: Primary Cohere reranker.
            fallback_compressor: Local cross-encoder used if Cohere fails.
        """
        config = get_config()
        self.vectorstore = vectorstore

        self.compressor = compressor
        self.fallback_compressor = fallback_compressor

        self.weights = [config.dense_weight, config.bm25_weight]
        self._dense = vectorstore.as_retriever(search_kwargs={"k": config.k_docs_to_retrieve})
        self._bm25 = None      # rebuilt after document changes
        self._pipeline = None  # rebuilt after document changes or weight updates

    def invalidate(self):
        """Reset cached retrievers after documents are added or removed."""
        self._bm25 = None
        self._pipeline = None 

    def set_weights(self, weights: list[float]):
        """Update dense/sparse blend weights; takes effect on next retrieve."""
        self.weights = weights
        self._pipeline = None

    def _get_pipeline(self):
        """Build and cache the hybrid + rerank pipeline with Cohere as primary and local cross-encoder as fallback."""
        if self._pipeline is not None:
            return self._pipeline

        result = self.vectorstore.get()
        if not result["documents"]:
            return None

        if self._bm25 is None:
            config = get_config()
            docs = [Document(page_content=t, metadata=m)
                    for t, m in zip(result["documents"], result["metadatas"])]
            self._bm25 = BM25Retriever.from_documents(docs, k=config.k_docs_to_retrieve)

        hybrid = EnsembleRetriever(
            retrievers=[self._dense, self._bm25],
            weights=self.weights
        )

        cohere_pipeline = ContextualCompressionRetriever(base_compressor=self.compressor, base_retriever=hybrid)
        local_pipeline = ContextualCompressionRetriever(base_compressor=self.fallback_compressor, base_retriever=hybrid)
        self._pipeline = cohere_pipeline.with_fallbacks([local_pipeline])

        return self._pipeline

    def retrieve(self, question: str) -> str:
        """Retrieve and format the most relevant document chunks for a given question."""
        pipeline = self._get_pipeline()
        if not pipeline:
            return ""
        return self._format_docs(pipeline.invoke(question))

    def _format_docs(self, docs: list[Document]) -> str:
        """Format retrieved documents into a single string with source labels."""
        return "\n".join(
            f"[{doc.metadata.get('source', '?')}]\n{doc.page_content}\n\n----"
            for doc in docs
        )


