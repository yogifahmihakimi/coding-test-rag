"""
RAG Engine - High-level interface for Retrieval-Augmented Generation operations

This module provides a clean, simplified interface for RAG operations by wrapping
the VectorStore with business logic and better error handling.
"""
from typing import List, Dict, Any, Optional
import logging
from app.services.vector_store import VectorStore
from app.core.config import settings

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    High-level RAG engine for document embedding and retrieval operations.
    
    This class provides a cleaner interface for RAG operations while delegating
    all vector database operations to VectorStore.
    """
    
    def __init__(self, db=None):
        """
        Initialize RAG engine
        
        Args:
            db: Optional database session (passed to VectorStore)
        """
        self.vector_store = VectorStore(db=db)
        logger.info("RAG Engine initialized")
    
    async def add_document(
        self, 
        content: str, 
        metadata: Dict[str, Any]
    ) -> bool:
        """
        Add a document to the RAG system
        
        This method embeds the document content and stores it in the vector database
        with associated metadata for later retrieval.
        
        Args:
            content: Text content to embed and store
            metadata: Metadata dictionary (should include document_id, fund_id, etc.)
            
        Returns:
            bool: True if successful, False otherwise
            
        Example:
            >>> await rag.add_document(
            ...     content="Fund performance for Q4 2023...",
            ...     metadata={
            ...         "document_id": 1,
            ...         "fund_id": 5,
            ...         "page_number": 3,
            ...         "chunk_type": "text"
            ...     }
            ... )
        """
        if not content or not content.strip():
            logger.warning("Attempted to add empty content")
            return False
        
        if not metadata:
            logger.warning("Attempted to add document without metadata")
            return False
        
        try:
            await self.vector_store.add_document(content, metadata)
            logger.debug(f"Successfully added document chunk to RAG (fund_id: {metadata.get('fund_id')})")
            return True
        except Exception as e:
            logger.error(f"Failed to add document to RAG: {str(e)}")
            return False
    
    async def search(
        self, 
        query: str, 
        k: Optional[int] = None,
        fund_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents using semantic similarity
        
        Args:
            query: Search query text
            k: Number of results to return (defaults to settings.TOP_K_RESULTS)
            fund_id: Optional fund ID to filter results
            
        Returns:
            List of relevant documents with similarity scores and metadata
            
        Example:
            >>> results = await rag.search(
            ...     query="What is the current DPI?",
            ...     k=5,
            ...     fund_id=3
            ... )
            >>> for result in results:
            ...     print(f"Score: {result['score']}, Content: {result['content']}")
        """
        if not query or not query.strip():
            logger.warning("Attempted to search with empty query")
            return []
        
        # Use default k from settings if not provided
        if k is None:
            k = settings.TOP_K_RESULTS
        
        # Build filter metadata
        filter_metadata = None
        if fund_id is not None:
            filter_metadata = {"fund_id": fund_id}
        
        try:
            results = await self.vector_store.similarity_search(
                query=query,
                k=k,
                filter_metadata=filter_metadata
            )
            logger.debug(f"Search returned {len(results)} results for query: '{query[:50]}...'")
            return results
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            return []
    
    def clear_documents(self, fund_id: Optional[int] = None) -> bool:
        """
        Clear documents from the RAG system
        
        Args:
            fund_id: Optional fund ID to clear specific fund's documents.
                    If None, clears all documents.
        
        Returns:
            bool: True if successful, False otherwise
            
        Example:
            >>> # Clear all documents for fund 3
            >>> rag.clear_documents(fund_id=3)
            >>> 
            >>> # Clear ALL documents (use with caution)
            >>> rag.clear_documents()
        """
        try:
            self.vector_store.clear(fund_id=fund_id)
            if fund_id:
                logger.info(f"Cleared documents for fund_id: {fund_id}")
            else:
                logger.warning("Cleared ALL documents from vector store")
            return True
        except Exception as e:
            logger.error(f"Failed to clear documents: {str(e)}")
            return False
    
    async def batch_add_documents(
        self, 
        documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Add multiple documents in batch
        
        Args:
            documents: List of dicts with 'content' and 'metadata' keys
            
        Returns:
            Dictionary with success count and errors
            
        Example:
            >>> documents = [
            ...     {"content": "Text 1", "metadata": {"document_id": 1, "fund_id": 1}},
            ...     {"content": "Text 2", "metadata": {"document_id": 1, "fund_id": 1}}
            ... ]
            >>> result = await rag.batch_add_documents(documents)
            >>> print(f"Added {result['success_count']} documents")
        """
        success_count = 0
        errors = []
        
        for i, doc in enumerate(documents):
            try:
                content = doc.get('content')
                metadata = doc.get('metadata')
                
                if not content or not metadata:
                    errors.append(f"Document {i}: Missing content or metadata")
                    continue
                
                success = await self.add_document(content, metadata)
                if success:
                    success_count += 1
                else:
                    errors.append(f"Document {i}: Failed to add")
            except Exception as e:
                errors.append(f"Document {i}: {str(e)}")
        
        logger.info(f"Batch add completed: {success_count}/{len(documents)} successful")
        
        return {
            "success_count": success_count,
            "total": len(documents),
            "errors": errors
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system
        
        Returns:
            Dictionary with system statistics
        """
        # This could be extended to provide actual stats from the vector store
        return {
            "vector_store_initialized": self.vector_store is not None,
            "embeddings_available": self.vector_store.embeddings is not None,
            "default_top_k": settings.TOP_K_RESULTS
        }

