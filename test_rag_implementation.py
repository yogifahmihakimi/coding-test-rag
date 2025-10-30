#!/usr/bin/env python3
"""
Test script for the RAG implementation
"""
import asyncio
import os
import sys
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_dir))

from app.services.table_parser import TableParser
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore
from app.services.query_engine import QueryEngine
from app.db.session import SessionLocal


async def test_table_parser():
    """Test table parser functionality"""
    print("🧪 Testing Table Parser...")
    
    parser = TableParser()
    
    # Test capital calls table
    capital_calls_data = [
        ['Date', 'Call Number', 'Amount', 'Description'],
        ['2023-01-15', 'Call 1', '$5,000,000', 'Initial Capital'],
        ['2023-06-20', 'Call 2', '$3,000,000', 'Follow-on']
    ]
    
    table_type = parser.classify_table(capital_calls_data)
    print(f"✅ Table classified as: {table_type}")
    
    if table_type == 'capital_calls':
        parsed_data = parser.parse_table(capital_calls_data, table_type, fund_id=1)
        print(f"✅ Parsed {len(parsed_data['records'])} records")
        print(f"   Errors: {parsed_data['errors']}")
    
    print()


async def test_vector_store():
    """Test vector store functionality"""
    print("🧪 Testing Vector Store...")
    
    try:
        vector_store = VectorStore()
        
        # Test adding a document
        test_content = "DPI (Distributions to Paid-In) is a key metric for measuring fund performance."
        test_metadata = {
            "document_id": 1,
            "fund_id": 1,
            "page_number": 1,
            "chunk_type": "text"
        }
        
        await vector_store.add_document(test_content, test_metadata)
        print("✅ Document added to vector store")
        
        # Test similarity search
        results = await vector_store.similarity_search("What is DPI?", k=3)
        print(f"✅ Found {len(results)} similar documents")
        
        if results:
            print(f"   Top result score: {results[0]['score']:.3f}")
            print(f"   Content preview: {results[0]['content'][:100]}...")
        
    except Exception as e:
        print(f"❌ Vector store test failed: {e}")
    
    print()


async def test_document_processor():
    """Test document processor with sample PDF"""
    print("🧪 Testing Document Processor...")
    
    # Check if sample PDF exists
    sample_pdf = Path(__file__).parent / "files" / "Sample_Fund_Performance_Report.pdf"
    
    if not sample_pdf.exists():
        print("❌ Sample PDF not found. Please run create_sample_pdf.py first.")
        return
    
    try:
        processor = DocumentProcessor()
        
        # Process the sample PDF
        result = await processor.process_document(
            file_path=str(sample_pdf),
            document_id=1,
            fund_id=1
        )
        
        print(f"✅ Document processing completed")
        print(f"   Status: {result['status']}")
        print(f"   Tables found: {result['tables_found']}")
        print(f"   Tables parsed: {result['tables_parsed']}")
        print(f"   Records stored: {result['records_stored']}")
        print(f"   Text chunks created: {result['text_chunks_created']}")
        
        if result['errors']:
            print(f"   Errors: {len(result['errors'])}")
            for error in result['errors'][:3]:  # Show first 3 errors
                print(f"     - {error}")
        
    except Exception as e:
        print(f"❌ Document processor test failed: {e}")
    
    print()


async def test_query_engine():
    """Test query engine functionality"""
    print("🧪 Testing Query Engine...")
    
    try:
        db = SessionLocal()
        query_engine = QueryEngine(db)
        
        # Test different types of queries
        test_queries = [
            "What does DPI mean?",
            "What is the current DPI?",
            "Show me all capital calls"
        ]
        
        for query in test_queries:
            print(f"   Testing query: '{query}'")
            
            response = await query_engine.process_query(
                query=query
            )
            
            print(f"   ✅ Response: {response['answer']}")
            print(f"   Sources: {len(response['sources'])}")
            print(f"   Processing time: {response['processing_time']}s")
            print()
        
        db.close()
        
    except Exception as e:
        print(f"❌ Query engine test failed: {e}")
    
    print()


async def main():
    """Run all tests"""
    print("🚀 Testing RAG Implementation")
    print("=" * 50)
    
    # Test individual components
    await test_table_parser()
    await test_vector_store()
    await test_document_processor()
    await test_query_engine()
    
    print("✅ All tests completed!")


if __name__ == "__main__":
    asyncio.run(main())
