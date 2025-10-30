"""
Document processing service using pdfplumber
"""
from typing import Dict, List, Any, Optional
import pdfplumber
import re
import json
from sqlalchemy.orm import Session
from app.core.config import settings
from app.services.table_parser import TableParser
from app.services.rag_engine import RAGEngine
from app.db.session import SessionLocal
from app.models.fund import Fund


class DocumentProcessor:
    """Process PDF documents and extract structured data"""
    
    def __init__(self):
        self.table_parser = TableParser()
        self.rag_engine = RAGEngine()
        self.extraction_llm = self._initialize_extraction_llm()
    
    def _initialize_extraction_llm(self):
        """
        Initialize LLM for fund extraction with fallback logic
        
        Priority:
        1. Google Gemini (gemini-2.5-flash-lite) if GOOGLE_API_KEY
        2. OpenAI (gpt-4-turbo-preview) if OPENAI_API_KEY
        3. None if neither available
        """
        # Try Google Gemini first
        if settings.GOOGLE_API_KEY:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                return ChatGoogleGenerativeAI(
                    model=settings.GOOGLE_MODEL,
                    google_api_key=settings.GOOGLE_API_KEY,
                    temperature=0,  # Deterministic for extraction
                    convert_system_message_to_human=True
                )
            except ImportError:
                print("Warning: langchain-google-genai not available")
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini: {e}")
        
        # Fall back to OpenAI
        if settings.OPENAI_API_KEY:
            try:
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(
                    model=settings.OPENAI_MODEL,
                    openai_api_key=settings.OPENAI_API_KEY,
                    temperature=0  # Deterministic for extraction
                )
            except ImportError:
                print("Warning: langchain-openai not available")
            except Exception as e:
                print(f"Warning: Failed to initialize OpenAI: {e}")
        
        # No LLM available
        print("Warning: No LLM available for fund extraction. Will create Unknown Fund.")
        return None
    
    def _parse_llm_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse and validate JSON response from LLM
        
        Args:
            response_text: LLM response text
            
        Returns:
            Parsed fund info dictionary
        """
        try:
            # Try to extract JSON from response (in case LLM adds extra text)
            # Look for JSON object pattern
            json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                fund_info = json.loads(json_str)
                
                # Validate and normalize the structure
                normalized = {
                    'name': fund_info.get('name'),
                    'gp_name': fund_info.get('gp_name'),
                    'vintage_year': fund_info.get('vintage_year'),
                    'fund_type': fund_info.get('fund_type')
                }
                
                # Convert vintage_year to int if it's a string
                if normalized['vintage_year'] and isinstance(normalized['vintage_year'], str):
                    try:
                        normalized['vintage_year'] = int(normalized['vintage_year'])
                    except ValueError:
                        normalized['vintage_year'] = None
                
                return normalized
            else:
                return {'name': None, 'gp_name': None, 'vintage_year': None, 'fund_type': None}
                
        except json.JSONDecodeError as e:
            return {'name': None, 'gp_name': None, 'vintage_year': None, 'fund_type': None}
        except Exception as e:
            return {'name': None, 'gp_name': None, 'vintage_year': None, 'fund_type': None}
    
    def _extract_fund_info(self, text: str) -> Dict[str, Any]:
        """
        Extract fund information from PDF text using LLM
        
        Args:
            text: PDF text content
            
        Returns:
            Dictionary with fund metadata (name, gp_name, vintage_year, fund_type)
        """
        # Default empty fund info
        default_fund_info = {
            'name': None,
            'gp_name': None,
            'vintage_year': None,
            'fund_type': None
        }
        
        # If no LLM available, return empty
        if self.extraction_llm is None:
            return default_fund_info
        
        try:
            # Truncate text if too long (keep first 3000 characters)
            text_to_extract = text[:3000] if len(text) > 3000 else text
            
            # Create extraction prompt
            prompt = f"""Extract fund information from the following PDF text and return ONLY a valid JSON object with no additional text or explanation.

Required JSON format:
{{
  "name": "Fund name (or null if not found)",
  "gp_name": "General Partner name (or null if not found)",
  "vintage_year": 2023 (as integer, or null if not found),
  "fund_type": "Venture Capital/Private Equity/Growth Equity/etc (or null if not found)"
}}

Rules:
- Extract exact values from the text
- If information is missing, use null
- For vintage_year, use only the year as an integer
- For fund_type, infer from context if not explicitly stated
- Return ONLY the JSON object, no markdown, no explanation

PDF Text:
{text_to_extract}

JSON:"""
            
            # Call LLM
            response = self.extraction_llm.invoke(prompt)
            
            # Extract content from response
            if hasattr(response, 'content'):
                response_text = response.content
            else:
                response_text = str(response)
            
            # Parse response
            fund_info = self._parse_llm_response(response_text)
            
            return fund_info
            
        except Exception as e:
            return default_fund_info
    
    def _get_or_create_fund(self, db: Session, fund_info: Dict[str, Any]) -> Optional[int]:
        """
        Get existing fund or create new one based on extracted information
        
        Args:
            db: Database session
            fund_info: Fund metadata dictionary
            
        Returns:
            Fund ID or None if creation fails
        """
        # If we don't have a fund name, we can't create/find a fund
        if not fund_info.get('name'):
            return None
        
        # Check if fund already exists by name
        existing_fund = db.query(Fund).filter(Fund.name == fund_info['name']).first()
        
        if existing_fund:
            return existing_fund.id
        
        # Create new fund
        try:
            new_fund = Fund(
                name=fund_info['name'],
                gp_name=fund_info.get('gp_name'),
                fund_type=fund_info.get('fund_type'),
                vintage_year=fund_info.get('vintage_year')
            )
            db.add(new_fund)
            db.commit()
            db.refresh(new_fund)
            return new_fund.id
        except Exception as e:
            db.rollback()
            return None
    
    async def process_document(self, file_path: str, document_id: int, fund_id: int = 1) -> Dict[str, Any]:
        """
        Process a PDF document
        
        Args:
            file_path: Path to the PDF file
            document_id: Database document ID
            fund_id: Fund ID (optional - will be extracted from PDF if not provided)
            
        Returns:
            Processing result with statistics
        """
        db = SessionLocal()
        processing_stats = {
            'document_id': document_id,
            'fund_id': fund_id,
            'status': 'processing',
            'tables_found': 0,
            'tables_parsed': 0,
            'records_stored': 0,
            'text_chunks_created': 0,
            'errors': [],
            'processing_time': 0
        }
        
        try:
            # Open PDF with pdfplumber
            with pdfplumber.open(file_path) as pdf:
                # If no fund_id provided, try to extract fund info from PDF
                if fund_id is None:
                    # Extract all text from first few pages for fund info
                    text_for_extraction = ""
                    for page in pdf.pages[:3]:  # Check first 3 pages
                        page_text = page.extract_text()
                        if page_text:
                            text_for_extraction += page_text + "\n"
                    
                    # Extract fund information
                    fund_info = self._extract_fund_info(text_for_extraction)
                    
                    # Try to get or create fund
                    if fund_info.get('name'):
                        fund_id = self._get_or_create_fund(db, fund_info)

                # Continue with processing
                all_text_content = []
                total_tables_processed = 0
                total_records_stored = 0
                
                # First pass: collect all page texts for context
                all_page_texts = []
                for page in pdf.pages:
                    all_page_texts.append(page.extract_text() or "")
                
                # Process each page
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        # Extract tables from page
                        tables = page.extract_tables()
                        processing_stats['tables_found'] += len(tables)
                        
                        # Build context for this page (previous + current)
                        page_context = ""
                        if page_num > 1:  # 1-indexed, so page_num-2 for previous page
                            page_context += all_page_texts[page_num - 2] + "\n\n"
                        page_context += all_page_texts[page_num - 1]  # Current page (0-indexed array)
                        
                        # Process each table
                        for table in tables:
                            if not table or len(table) < 2:
                                continue
                            
                            # Classify table (keyword-based, may return None for generic headers)
                            table_type = self.table_parser.classify_table(table)
                            
                            # Only skip if no classification AND no LLM available
                            if not table_type and self.table_parser.table_llm is None:
                                continue  # Skip only if regex can't classify AND no LLM
                            
                            # Parse table with page context (LLM can classify even if table_type is None)
                            parsed_data = self.table_parser.parse_table(
                                table, 
                                table_type, 
                                fund_id,
                                page_context=page_context[:1500]  # Limit to 1500 chars
                            )

                            # Store records in database
                            storage_result = self.table_parser.store_records(db, parsed_data)
                            
                            if storage_result['success']:
                                processing_stats['tables_parsed'] += 1
                                total_records_stored += storage_result['stored_count']
                            
                            # Add parsing errors to stats
                            processing_stats['errors'].extend(parsed_data.get('errors', []))
                            processing_stats['errors'].extend(storage_result.get('storage_errors', []))
                        
                        # Extract text content (excluding tables)
                        page_text = page.extract_text()
                        if page_text:
                            # Clean text
                            cleaned_text = self._clean_text(page_text)
                            if cleaned_text:
                                all_text_content.append({
                                    'content': cleaned_text,
                                    'page_number': page_num,
                                    'document_id': document_id,
                                    'fund_id': fund_id
                                })
                    
                    except Exception as e:
                        processing_stats['errors'].append(f"Error processing page {page_num}: {str(e)}")
                
                # Create text chunks and store in vector database
                if all_text_content:
                    chunks = self._chunk_text(all_text_content)
                    processing_stats['text_chunks_created'] = len(chunks)
                    # Store chunks in vector store via RAG engine
                    for chunk in chunks:
                        try:
                            await self.rag_engine.add_document(
                                content=chunk['content'],
                                metadata=chunk['metadata']
                            )
                        except Exception as e:
                            processing_stats['errors'].append(f"Error storing text chunk: {str(e)}")
                
                processing_stats['records_stored'] = total_records_stored
                processing_stats['status'] = 'completed' if not processing_stats['errors'] else 'completed_with_errors'

        except Exception as e:
            processing_stats['status'] = 'failed'
            processing_stats['errors'].append(f"Document processing failed: {str(e)}")
        
        finally:
            db.close()
        
        return processing_stats
    
    def _chunk_text(self, text_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk text content for vector storage
        
        Args:
            text_content: List of text content with metadata
            
        Returns:
            List of text chunks with metadata
        """
        chunks = []
        
        for text_item in text_content:
            content = text_item['content']
            metadata = {
                'document_id': text_item['document_id'],
                'fund_id': text_item['fund_id'],
                'page_number': text_item['page_number'],
                'chunk_type': 'text'
            }
            
            # Split content into paragraphs first
            paragraphs = content.split('\n\n')
            
            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if not paragraph:
                    continue
                
                # If paragraph is small enough, use as single chunk
                if len(paragraph) <= settings.CHUNK_SIZE:
                    chunks.append({
                        'content': paragraph,
                        'metadata': metadata.copy()
                    })
                else:
                    # Split large paragraph into smaller chunks with overlap
                    paragraph_chunks = self._split_paragraph(paragraph, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
                    
                    for i, chunk_text in enumerate(paragraph_chunks):
                        chunk_metadata = metadata.copy()
                        chunk_metadata['chunk_index'] = i
                        chunk_metadata['total_chunks'] = len(paragraph_chunks)
                        
                        chunks.append({
                            'content': chunk_text,
                            'metadata': chunk_metadata
                        })
        
        return chunks
    
    def _split_paragraph(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split a paragraph into chunks with overlap"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                search_start = max(start + chunk_size - 100, start)
                sentence_end = text.rfind('.', search_start, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    def _table_to_text(self, table: List[List[str]], table_type: str) -> str:
        """
        Convert table data to readable text format for vector DB
        
        Args:
            table: Table data as list of rows
            table_type: Type of table
            
        Returns:
            Formatted text representation of table
        """
        if not table or len(table) < 1:
            return ""
        
        try:
            lines = []
            # Add table type as header
            lines.append(f"Table Type: {table_type}")
            lines.append("")
            
            # Format each row
            for i, row in enumerate(table):
                if i == 0:
                    # Header row
                    lines.append("Headers: " + " | ".join([str(cell) if cell else "" for cell in row]))
                    lines.append("-" * 50)
                else:
                    # Data row
                    row_text = " | ".join([str(cell) if cell else "" for cell in row])
                    if row_text.strip():  # Only add non-empty rows
                        lines.append(f"Row {i}: {row_text}")
            
            return "\n".join(lines)
        except Exception as e:
            return ""
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers (simple patterns)
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)  # Standalone page numbers
        text = re.sub(r'Page \d+', '', text, flags=re.IGNORECASE)  # "Page X" patterns
        
        # Remove table-like content that might have been extracted as text
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Skip lines that look like table headers (all caps, short)
            if len(line) < 50 and line.isupper():
                continue
            
            # Skip lines that are mostly numbers and symbols (likely table data)
            if len(re.findall(r'[\d\s\-\$,\%]+', line)) / len(line) > 0.7:
                continue
            
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines).strip()
