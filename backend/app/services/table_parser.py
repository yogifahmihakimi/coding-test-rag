"""
Table parser service for classifying and parsing fund performance tables
"""
from typing import Dict, List, Any, Optional, Tuple
import re
import json
from datetime import datetime
from decimal import Decimal
from sqlalchemy.orm import Session
from ..models.transaction import CapitalCall, Distribution, Adjustment
from ..models.fund import Fund
from ..core.config import settings


class TableParser:
    """Parse and classify tables from PDF documents"""
    
    def __init__(self):
        # Keywords for table classification (used as fallback)
        self.capital_call_keywords = [
            'capital call', 'call', 'contribution', 'drawdown', 'capital called',
            'call date', 'call number', 'amount called'
        ]
        
        self.distribution_keywords = [
            'distribution', 'distributions', 'return', 'dividend', 'income',
            'distribution date', 'distribution type', 'recallable', 'returned'
        ]
        
        self.adjustment_keywords = [
            'adjustment', 'adjustments', 'rebalance', 'recalled', 'clawback',
            'adjustment date', 'adjustment type', 'contribution adjustment'
        ]
        
        # Initialize LLM for table extraction
        self.table_llm = self._initialize_table_llm()
    
    def _initialize_table_llm(self):
        """
        Initialize LLM for table extraction with fallback logic
        
        Priority:
        1. Google Gemini (gemini-2.5-flash-lite) if GOOGLE_API_KEY
        2. OpenAI (gpt-4-turbo-preview) if OPENAI_API_KEY
        3. None if neither available (use regex fallback)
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
                print("Warning: langchain-google-genai not available for table extraction")
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini for tables: {e}")
        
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
                print("Warning: langchain-openai not available for table extraction")
            except Exception as e:
                print(f"Warning: Failed to initialize OpenAI for tables: {e}")
        
        # No LLM available - will use regex fallback
        print("Warning: No LLM available for table extraction. Using regex parser.")
        return None
    
    def _parse_table_response(self, response_text: str, fund_id: int) -> Dict[str, Any]:
        """
        Parse and validate JSON response from LLM
        
        Args:
            response_text: LLM response text
            fund_id: Fund ID to add to records
            
        Returns:
            Parsed table data dictionary
        """
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                json_str = json_match.group(0)
                data = json.loads(json_str)
                
                # Validate structure
                if 'table_type' not in data or 'records' not in data:
                    return {'records': [], 'errors': ['Invalid response structure'], 'table_type': None}
                
                # Validate and filter records
                valid_records = []
                validation_errors = []
                
                for record in data['records']:
                    record['fund_id'] = fund_id
                    
                    # Validate record has required fields
                    is_valid, error = self._validate_record(record, data['table_type'])
                    if not is_valid:
                        validation_errors.append(f"Skipped record - {error}: {record.get('adjustment_type') or record.get('call_type') or record.get('distribution_type', 'Unknown')}")
                    else:
                        valid_records.append(record)
                
                # Return with standard structure
                return {
                    'records': valid_records,
                    'errors': validation_errors,
                    'table_type': data['table_type'],
                    'total_records': len(valid_records)
                }
            else:
                return {'records': [], 'errors': ['No JSON in response'], 'table_type': None}
                
        except json.JSONDecodeError as e:
            return {'records': [], 'errors': [f'JSON parsing error: {str(e)}'], 'table_type': None}
        except Exception as e:
            return {'records': [], 'errors': [f'Parsing error: {str(e)}'], 'table_type': None}
    
    def _validate_record(self, record: Dict[str, Any], table_type: str) -> Tuple[bool, Optional[str]]:
        """
        Validate that a record has all required fields for SQL insertion
        
        Args:
            record: Record dictionary to validate
            table_type: Type of table (capital_calls, distributions, adjustments)
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = {
            'capital_calls': ['call_date', 'amount'],
            'distributions': ['distribution_date', 'amount'],
            'adjustments': ['adjustment_date', 'amount']
        }
        
        if table_type not in required_fields:
            return False, f"Unknown table type: {table_type}"
        
        missing_fields = []
        for field in required_fields[table_type]:
            if field not in record or record[field] is None:
                missing_fields.append(field)
        
        if missing_fields:
            return False, f"Missing required fields: {', '.join(missing_fields)}"
        
        return True, None
    
    def _extract_table_with_llm(
        self, 
        table_data: List[List[str]], 
        fund_id: int,
        context: str = ""
    ) -> Dict[str, Any]:
        """
        Extract table data using LLM
        
        Args:
            table_data: Raw table data from pdfplumber
            fund_id: Fund ID for records
            context: Text context from surrounding pages
            
        Returns:
            Dictionary with parsed records
        """
        if not table_data or len(table_data) < 2:
            return {'records': [], 'errors': ['Empty or invalid table'], 'table_type': None}
        
        try:
            # Convert table to readable format for LLM
            table_str = ""
            for i, row in enumerate(table_data):
                row_str = " | ".join([str(cell) if cell else "" for cell in row])
                table_str += f"Row {i}: {row_str}\n"
            
            # Add context section if available
            context_section = ""
            if context:
                context_section = f"""
Context from surrounding pages (this helps identify the table type):
{context[:800]}

IMPORTANT: Use this context to determine the correct table type.
- If context mentions "Adjustments", classify as "adjustments" even if data contains "distribution" keywords
- If context mentions "Capital Calls", classify as "capital_calls"
- If context mentions "Distributions" and NOT "Adjustments", classify as "distributions"

"""
            
            # Create extraction prompt
            prompt = f"""You are a financial data extraction assistant. Extract data from this table and classify it.

{context_section}

Table Data:
{table_str}

Instructions:
1. Classify the table type based on BOTH the context above and the table data
2. The context is crucial - if it says "Adjustments", this is an adjustments table
3. Extract ALL data rows (skip header row)
4. Return ONLY a valid JSON object, no explanation

For capital_calls:
{{
  "table_type": "capital_calls",
  "records": [
    {{
      "call_date": "YYYY-MM-DD",
      "call_type": "string",
      "amount": numeric_value,
      "description": "string"
    }}
  ]
}}

For distributions:
{{
  "table_type": "distributions",
  "records": [
    {{
      "distribution_date": "YYYY-MM-DD",
      "distribution_type": "string",
      "is_recallable": boolean,
      "amount": numeric_value,
      "description": "string"
    }}
  ]
}}

For adjustments:
{{
  "table_type": "adjustments",
  "records": [
    {{
      "adjustment_date": "YYYY-MM-DD",
      "adjustment_type": "string",
      "category": "string",
      "amount": numeric_value,
      "is_contribution_adjustment": boolean,
      "description": "string"
    }}
  ]
}}

Rules:
- Dates must be YYYY-MM-DD format
- Amounts should be positive numbers (remove $, commas, convert K/M to actual numbers)
- For is_recallable: true if "Yes", "True", "Recallable", false otherwise
- For is_contribution_adjustment: true if type contains "contribution", false otherwise
- Extract ALL data rows
- Return ONLY the JSON object

JSON:"""
            
            # Call LLM
            response = self.table_llm.invoke(prompt)
            
            # Extract content from response
            if hasattr(response, 'content'):
                response_text = response.content
            else:
                response_text = str(response)
            
            # Parse response
            result = self._parse_table_response(response_text, fund_id)
            
            return result
            
        except Exception as e:
            return {'records': [], 'errors': [f'LLM extraction error: {str(e)}'], 'table_type': None}
    
    def classify_table(self, table_data: List[List[str]]) -> Optional[str]:
        """
        Classify a table based on its headers
        
        Args:
            table_data: List of rows, where each row is a list of strings
            
        Returns:
            Table type: 'capital_calls', 'distributions', 'adjustments', or None
        """
        if not table_data or len(table_data) < 2:
            return None
        
        # Get header row (first row)
        header_row = table_data[0]
        header_text = ' '.join([str(cell).lower() for cell in header_row if cell])
        
        # Check for capital calls
        if any(keyword in header_text for keyword in self.capital_call_keywords):
            return 'capital_calls'
        
        # Check for distributions
        if any(keyword in header_text for keyword in self.distribution_keywords):
            return 'distributions'
        
        # Check for adjustments
        if any(keyword in header_text for keyword in self.adjustment_keywords):
            return 'adjustments'
        
        return None
    
    def parse_table(
        self, 
        table_data: List[List[str]], 
        table_type: str, 
        fund_id: int,
        page_context: str = ""
    ) -> Dict[str, Any]:
        """
        Parse a classified table and return structured data
        
        Uses LLM extraction first, falls back to regex parsing if LLM fails.
        
        Args:
            table_data: Raw table data
            table_type: Type of table ('capital_calls', 'distributions', 'adjustments') or None
            fund_id: Fund ID for the data
            page_context: Text context from surrounding pages to help classification
            
        Returns:
            Dictionary with parsed records and metadata
        """
        if not table_data or len(table_data) < 2:
            return {"records": [], "errors": ["Empty or invalid table"]}
        
        # Try LLM extraction first (even if table_type is None)
        if self.table_llm is not None:
            try:
                result = self._extract_table_with_llm(table_data, fund_id, context=page_context)
                
                # If we got records, use them
                if result.get('records'):
                    return result
            except Exception as e:
                pass
        
        # Fallback to regex parsing (only if table_type is known)
        if table_type:
            header_row = table_data[0]
            data_rows = table_data[1:]
            
            try:
                if table_type == 'capital_calls':
                    return self._parse_capital_calls(header_row, data_rows, fund_id)
                elif table_type == 'distributions':
                    return self._parse_distributions(header_row, data_rows, fund_id)
                elif table_type == 'adjustments':
                    return self._parse_adjustments(header_row, data_rows, fund_id)
                else:
                    return {"records": [], "errors": [f"Unknown table type: {table_type}"]}
            except Exception as e:
                return {"records": [], "errors": [f"Error parsing {table_type}: {str(e)}"]}
        else:
            # No table_type and no LLM or LLM failed
            return {
                "records": [], 
                "errors": ["Unable to classify table and LLM extraction failed or unavailable"],
                "table_type": None
            }
    
    def _parse_capital_calls(self, headers: List[str], rows: List[List[str]], fund_id: int) -> Dict[str, Any]:
        """Parse capital calls table"""
        # Map headers to expected columns
        header_map = self._map_headers(headers, {
            'date': ['date', 'call date', 'transaction date'],
            'type': ['type', 'call type', 'description'],
            'amount': ['amount', 'call amount', 'amount called', 'value'],
            'description': ['description', 'notes', 'comment']
        })
        
        records = []
        errors = []
        
        for i, row in enumerate(rows):
            try:
                # Extract data based on mapped headers
                date_str = self._get_cell_value(row, header_map.get('date'))
                call_type = self._get_cell_value(row, header_map.get('type'))
                amount_str = self._get_cell_value(row, header_map.get('amount'))
                description = self._get_cell_value(row, header_map.get('description'))
                
                # Parse date
                call_date = self._parse_date(date_str)
                if not call_date:
                    errors.append(f"Row {i+2}: Invalid date '{date_str}'")
                    continue
                
                # Parse amount
                amount = self._parse_amount(amount_str)
                if amount is None:
                    errors.append(f"Row {i+2}: Invalid amount '{amount_str}'")
                    continue
                
                # Create record
                record = {
                    'fund_id': fund_id,
                    'call_date': call_date,
                    'call_type': call_type or 'Capital Call',
                    'amount': amount,
                    'description': description or f'Capital call on {call_date}'
                }
                records.append(record)
                
            except Exception as e:
                errors.append(f"Row {i+2}: {str(e)}")
        
        return {
            'records': records,
            'errors': errors,
            'table_type': 'capital_calls',
            'total_records': len(records)
        }
    
    def _parse_distributions(self, headers: List[str], rows: List[List[str]], fund_id: int) -> Dict[str, Any]:
        """Parse distributions table"""
        # Map headers to expected columns
        header_map = self._map_headers(headers, {
            'date': ['date', 'distribution date', 'transaction date'],
            'type': ['type', 'distribution type', 'category'],
            'amount': ['amount', 'distribution amount', 'value'],
            'recallable': ['recallable', 'recalled', 'clawback'],
            'description': ['description', 'notes', 'comment']
        })
        
        records = []
        errors = []
        
        for i, row in enumerate(rows):
            try:
                # Extract data based on mapped headers
                date_str = self._get_cell_value(row, header_map.get('date'))
                dist_type = self._get_cell_value(row, header_map.get('type'))
                amount_str = self._get_cell_value(row, header_map.get('amount'))
                recallable_str = self._get_cell_value(row, header_map.get('recallable'))
                description = self._get_cell_value(row, header_map.get('description'))
                
                # Parse date
                distribution_date = self._parse_date(date_str)
                if not distribution_date:
                    errors.append(f"Row {i+2}: Invalid date '{date_str}'")
                    continue
                
                # Parse amount
                amount = self._parse_amount(amount_str)
                if amount is None:
                    errors.append(f"Row {i+2}: Invalid amount '{amount_str}'")
                    continue
                
                # Parse recallable flag
                is_recallable = self._parse_boolean(recallable_str)
                
                # Create record
                record = {
                    'fund_id': fund_id,
                    'distribution_date': distribution_date,
                    'distribution_type': dist_type or 'Distribution',
                    'amount': amount,
                    'is_recallable': is_recallable,
                    'description': description or f'Distribution on {distribution_date}'
                }
                records.append(record)
                
            except Exception as e:
                errors.append(f"Row {i+2}: {str(e)}")
        
        return {
            'records': records,
            'errors': errors,
            'table_type': 'distributions',
            'total_records': len(records)
        }
    
    def _parse_adjustments(self, headers: List[str], rows: List[List[str]], fund_id: int) -> Dict[str, Any]:
        """Parse adjustments table"""
        # Map headers to expected columns
        header_map = self._map_headers(headers, {
            'date': ['date', 'adjustment date', 'transaction date'],
            'type': ['type', 'adjustment type', 'category'],
            'amount': ['amount', 'adjustment amount', 'value'],
            'description': ['description', 'notes', 'comment']
        })
        
        records = []
        errors = []
        
        for i, row in enumerate(rows):
            try:
                # Extract data based on mapped headers
                date_str = self._get_cell_value(row, header_map.get('date'))
                adj_type = self._get_cell_value(row, header_map.get('type'))
                amount_str = self._get_cell_value(row, header_map.get('amount'))
                description = self._get_cell_value(row, header_map.get('description'))
                
                # Parse date
                adjustment_date = self._parse_date(date_str)
                if not adjustment_date:
                    errors.append(f"Row {i+2}: Invalid date '{date_str}'")
                    continue
                
                # Parse amount
                amount = self._parse_amount(amount_str)
                if amount is None:
                    errors.append(f"Row {i+2}: Invalid amount '{amount_str}'")
                    continue
                
                # Determine if it's a contribution adjustment
                is_contribution_adjustment = 'contribution' in (adj_type or '').lower()
                
                # Create record
                record = {
                    'fund_id': fund_id,
                    'adjustment_date': adjustment_date,
                    'adjustment_type': adj_type or 'Adjustment',
                    'category': adj_type or 'General',
                    'amount': amount,
                    'is_contribution_adjustment': is_contribution_adjustment,
                    'description': description or f'Adjustment on {adjustment_date}'
                }
                records.append(record)
                
            except Exception as e:
                errors.append(f"Row {i+2}: {str(e)}")
        
        return {
            'records': records,
            'errors': errors,
            'table_type': 'adjustments',
            'total_records': len(records)
        }
    
    def _map_headers(self, headers: List[str], expected_columns: Dict[str, List[str]]) -> Dict[str, int]:
        """Map actual headers to expected column names"""
        header_map = {}
        
        for expected_name, keywords in expected_columns.items():
            for i, header in enumerate(headers):
                if header and any(keyword in str(header).lower() for keyword in keywords):
                    header_map[expected_name] = i
                    break
        
        return header_map
    
    def _get_cell_value(self, row: List[str], column_index: Optional[int]) -> Optional[str]:
        """Get cell value safely"""
        if column_index is None or column_index >= len(row):
            return None
        
        value = row[column_index]
        return str(value).strip() if value else None
    
    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse date string to datetime object"""
        if not date_str:
            return None
        
        # Common date formats
        date_formats = [
            '%Y-%m-%d',      # 2023-01-15
            '%m/%d/%Y',      # 01/15/2023
            '%d/%m/%Y',      # 15/01/2023
            '%Y-%m-%d %H:%M:%S',  # 2023-01-15 00:00:00
            '%B %d, %Y',     # January 15, 2023
            '%b %d, %Y',     # Jan 15, 2023
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue
        
        return None
    
    def _parse_amount(self, amount_str: Optional[str]) -> Optional[Decimal]:
        """Parse amount string to Decimal"""
        if not amount_str:
            return None
        
        # Convert to string and remove whitespace
        amount_str = str(amount_str).strip()
        
        # Handle negative amounts (check for minus sign or parentheses)
        is_negative = amount_str.startswith('-') or (amount_str.startswith('(') and amount_str.endswith(')'))
        if is_negative:
            amount_str = amount_str.lstrip('-(').rstrip(')')
        
        # Remove currency symbols
        amount_str = re.sub(r'[$€£¥]', '', amount_str).strip()
        
        # Extract the number pattern: digits with optional commas (thousands) and optional decimal point
        # Pattern matches: 5,000,000 or 5000000 or 5,000,000.50 or 5000.50
        match = re.search(r'(\d+(?:,\d{3})*(?:\.\d+)?)', amount_str)
        if not match:
            return None
        
        # Get the matched number string
        number_str = match.group(1)
        
        # Remove commas (thousands separators)
        cleaned = number_str.replace(',', '')
        
        try:
            amount = Decimal(cleaned)
            return -amount if is_negative else amount
        except (ValueError, TypeError):
            return None
    
    def _parse_boolean(self, bool_str: Optional[str]) -> bool:
        """Parse boolean string"""
        if not bool_str:
            return False
        
        bool_str = str(bool_str).lower().strip()
        return bool_str in ['yes', 'true', '1', 'y', 'recallable']
    
    def store_records(self, db: Session, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Store parsed records in database
        
        Args:
            db: Database session
            parsed_data: Parsed data from parse_table method
            
        Returns:
            Storage result with counts and errors
        """
        table_type = parsed_data.get('table_type')
        records = parsed_data.get('records', [])
        errors = parsed_data.get('errors', [])
        
        stored_count = 0
        skipped_count = 0
        storage_errors = []
        
        try:
            for i, record in enumerate(records):
                try:
                    if table_type == 'capital_calls':
                        db_record = CapitalCall(**record)
                    elif table_type == 'distributions':
                        db_record = Distribution(**record)
                    elif table_type == 'adjustments':
                        db_record = Adjustment(**record)
                    else:
                        skipped_count += 1
                        continue
                    
                    db.add(db_record)
                    stored_count += 1
                    
                except Exception as e:
                    error_msg = f"Error storing record {i+1}: {str(e)}"
                    storage_errors.append(error_msg)
                    skipped_count += 1
            
            db.commit()
            
        except Exception as e:
            db.rollback()
            error_msg = f"Database error: {str(e)}"
            storage_errors.append(error_msg)
        
        return {
            'stored_count': stored_count,
            'skipped_count': skipped_count,
            'total_records': len(records),
            'parsing_errors': errors,
            'storage_errors': storage_errors,
            'success': stored_count > 0
        }
