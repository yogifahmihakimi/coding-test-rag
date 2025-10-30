"""
Vector store service using pgvector (PostgreSQL extension)

TODO: Implement vector storage using pgvector
- Create embeddings table in PostgreSQL
- Store document chunks with vector embeddings
- Implement similarity search using pgvector operators
- Handle metadata filtering
"""
from typing import List, Dict, Any, Optional
import numpy as np
import json
from sqlalchemy.orm import Session
from sqlalchemy import text
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from app.core.config import settings
from app.db.session import SessionLocal


class VectorStore:
    """pgvector-based vector store for document embeddings"""
    
    def __init__(self, db: Session = None):
        self.db = db or SessionLocal()
        self.embeddings = self._initialize_embeddings()
        self._ensure_extension()
    
    def _initialize_embeddings(self):
        """Initialize embedding model"""
        if settings.GOOGLE_API_KEY:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                return GoogleGenerativeAIEmbeddings(
                    model=settings.GOOGLE_EMBEDDING_MODEL,
                    google_api_key=settings.GOOGLE_API_KEY
                )
            except ImportError:
                print("Warning: langchain-google-genai not available")
                return None
        elif settings.OPENAI_API_KEY:
            return OpenAIEmbeddings(
                model=settings.OPENAI_EMBEDDING_MODEL,
                openai_api_key=settings.OPENAI_API_KEY
            )
        else:
            # Fallback to local embeddings
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
                return HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            except ImportError:
                # If sentence-transformers is not available, use a simple fallback
                print("Warning: sentence-transformers not available, using dummy embeddings")
                return None
    
    def _ensure_extension(self):
        """
        Ensure pgvector extension is enabled
        
        TODO: Implement this method
        - Execute: CREATE EXTENSION IF NOT EXISTS vector;
        - Create embeddings table if not exists
        """
        try:
            # Enable pgvector extension
            self.db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            
            if self.embeddings:
                try:
                    test_vec = self.embeddings.embed_query("dim probe")
                    dimension = len(test_vec)
                except:
                    dimension = 768  # fallback for Gemini
            else:
                dimension = 384
            
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS document_embeddings (
                id SERIAL PRIMARY KEY,
                document_id INTEGER,
                fund_id INTEGER,
                content TEXT NOT NULL,
                embedding vector({dimension}),
                metadata JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
            
            self.db.execute(text(create_table_sql))
            self.db.commit()
        except Exception as e:
            print(f"Error ensuring pgvector extension: {e}")
            self.db.rollback()
    
    async def add_document(self, content: str, metadata: Dict[str, Any]):
        """
        Add a document to the vector store
        
        Args:
            content: Text content to embed
            metadata: Metadata dictionary
        """
        try:
            # Generate embedding
            embedding = await self._get_embedding(content)
            embedding_list = embedding.tolist()
            
            # Convert embedding list to proper pgvector format
            embedding_str = '[' + ','.join(map(str, embedding_list)) + ']'
            
            # Insert into database
            # Use json.dumps for proper JSON serialization
            # Use raw SQL with psycopg2 parameter binding to avoid SQLAlchemy parameter format conflicts
            # Get the underlying psycopg2 connection
            raw_connection = self.db.connection().connection
            
            cursor = raw_connection.cursor()
            
            try:
                cursor.execute("""
                    INSERT INTO document_embeddings (document_id, fund_id, content, embedding, metadata)
                    VALUES (%s, %s, %s, %s::vector, %s::jsonb)
                """, (
                    metadata.get("document_id"),
                    metadata.get("fund_id"),
                    content,
                    embedding_str,
                    json.dumps(metadata)
                ))
                
                raw_connection.commit()
                self.db.commit()  # Also commit the session
            except Exception:
                raw_connection.rollback()
                raise
            finally:
                cursor.close()
        except Exception as e:
            print(f"Error adding document: {e}")
            self.db.rollback()
            raise
    
    async def similarity_search(
        self, 
        query: str, 
        k: int = 5, 
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using cosine similarity
        
        Args:
            query: Search query
            k: Number of results to return
            filter_metadata: Optional metadata filters (e.g., {"fund_id": 1})
            
        Returns:
            List of similar documents with scores
        """
        try:
            # Generate query embedding
            query_embedding = await self._get_embedding(query)
            embedding_list = query_embedding.tolist()
            
            # Convert embedding list to proper pgvector format
            embedding_str = '[' + ','.join(map(str, embedding_list)) + ']'
            
            # Build query with optional filters using raw SQL with psycopg2
            # Get the underlying psycopg2 connection
            raw_connection = self.db.connection().connection
            cursor = raw_connection.cursor()
            
            try:
                # Build WHERE clause and parameters
                where_clause = ""
                filter_params = []
                
                if filter_metadata:
                    conditions = []
                    for key, value in filter_metadata.items():
                        if key in ["document_id", "fund_id"]:
                            conditions.append(f"{key} = %s")
                            filter_params.append(value)
                    if conditions:
                        where_clause = "WHERE " + " AND ".join(conditions)
                
                # Search using cosine distance (<=> operator)
                # Use raw SQL with psycopg2 %s parameter binding
                # Parameters: filter params first, then query_embedding (for comparison), query_embedding (for ordering), k (limit)
                
                # Build the SELECT clause with the first embedding parameter
                # Build ORDER BY with the second embedding parameter
                # Build WHERE clause with filter parameters
                # LIMIT uses the last parameter
                
                # If we have filters, they come first in the SQL, so they should be first in params
                # Then embedding for SELECT, then embedding for ORDER BY, then k
                search_sql = f"""
                    SELECT 
                        id,
                        document_id,
                        fund_id,
                        content,
                        metadata,
                        1 - (embedding <=> %s::vector) as similarity_score
                    FROM document_embeddings
                    {where_clause}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                
                # Parameter order must match SQL structure:
                # SELECT ... embedding <=> %s (first embedding param)
                # FROM ... WHERE fund_id = %s (filter param)
                # ORDER BY embedding <=> %s (second embedding param)  
                # LIMIT %s (k param)
                # So order is: [embedding_for_SELECT, filter_params..., embedding_for_ORDER_BY, k]
                if filter_params:
                    params = [embedding_str] + filter_params + [embedding_str, k]
                else:
                    params = [embedding_str, embedding_str, k]
                
                cursor.execute(search_sql, params)
                rows = cursor.fetchall()
                
                # Format results
                results = []
                for row in rows:
                    results.append({
                        "id": row[0],
                        "document_id": row[1],
                        "fund_id": row[2],
                        "content": row[3],
                        "metadata": row[4],
                        "score": float(row[5]) if row[5] is not None else 0.0
                    })
                
                return results
            finally:
                cursor.close()
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
    
    async def _get_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text"""
        if self.embeddings is None:
            # Return dummy embedding if no embedding model available
            dimension = 1536 if settings.GOOGLE_API_KEY else (1536 if settings.OPENAI_API_KEY else 384)
            return np.random.random(dimension).astype(np.float32)
        
        try:
            if hasattr(self.embeddings, 'embed_query'):
                # For OpenAI or Gemini embeddings
                embedding = self.embeddings.embed_query(text)
            else:
                # For HuggingFace embeddings
                embedding = self.embeddings.encode(text)
            
            return np.array(embedding, dtype=np.float32)
        except Exception as e:
            print(f"Error generating embedding: {e}")
            # Return zero vector as fallback
            dimension = 768 if settings.GOOGLE_API_KEY else (1536 if settings.OPENAI_API_KEY else 384)
            return np.zeros(dimension, dtype=np.float32)
    
    def clear(self, fund_id: Optional[int] = None):
        """
        Clear the vector store
        
        TODO: Implement this method
        - Delete all embeddings (or filter by fund_id)
        """
        try:
            if fund_id:
                delete_sql = text("DELETE FROM document_embeddings WHERE fund_id = :fund_id")
                self.db.execute(delete_sql, {"fund_id": fund_id})
            else:
                delete_sql = text("DELETE FROM document_embeddings")
                self.db.execute(delete_sql)
            
            self.db.commit()
        except Exception as e:
            print(f"Error clearing vector store: {e}")
            self.db.rollback()
