"""
Text chunking strategies with overlap support
"""
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class ChunkMetadata:
    """Metadata for a text chunk"""
    chunk_index: int
    char_start: int
    char_end: int
    char_count: int
    chunk_size: int
    overlap: int


class TextChunker:
    """Handles text chunking with various strategies"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target size for each chunk in characters
            overlap: Number of overlapping characters between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
            
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of dicts with 'content' and 'metadata'
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_content = text[start:end]
            
            # Create metadata
            metadata = ChunkMetadata(
                chunk_index=chunk_index,
                char_start=start,
                char_end=end,
                char_count=len(chunk_content),
                chunk_size=self.chunk_size,
                overlap=self.overlap
            )
            
            chunks.append({
                "content": chunk_content,
                "metadata": {
                    "chunk_index": metadata.chunk_index,
                    "char_start": metadata.char_start,
                    "char_end": metadata.char_end,
                    "char_count": metadata.char_count,
                    "chunk_size": metadata.chunk_size,
                    "overlap": metadata.overlap
                }
            })
            
            # Move to next chunk with overlap
            start = end - self.overlap
            chunk_index += 1
            
            # Prevent infinite loop on last chunk
            if start >= len(text) - self.overlap:
                break
        
        return chunks
    
    def chunk_by_sentences(self, text: str, approximate: bool = True) -> List[Dict[str, Any]]:
        """
        Chunk text by sentences while respecting chunk_size
        
        Args:
            text: Input text
            approximate: If True, use simple sentence splitting (faster)
                        If False, use more sophisticated NLP (requires nltk)
        
        Returns:
            List of chunks with sentence boundaries
        """
        if approximate:
            # Simple sentence splitting
            sentences = self._simple_sentence_split(text)
        else:
            # TODO: Use nltk.sent_tokenize for better sentence detection
            sentences = self._simple_sentence_split(text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_index = 0
        char_start = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_size + sentence_len > self.chunk_size and current_chunk:
                chunk_content = " ".join(current_chunk)
                chunks.append({
                    "content": chunk_content,
                    "metadata": {
                        "chunk_index": chunk_index,
                        "char_start": char_start,
                        "char_end": char_start + len(chunk_content),
                        "char_count": len(chunk_content),
                        "sentence_count": len(current_chunk),
                        "chunk_size": self.chunk_size,
                        "strategy": "sentence_based"
                    }
                })
                
                # Start new chunk with overlap (keep last sentence if overlap allows)
                if self.overlap > 0 and current_chunk:
                    overlap_sentences = []
                    overlap_size = 0
                    for sent in reversed(current_chunk):
                        if overlap_size + len(sent) <= self.overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_size += len(sent)
                        else:
                            break
                    current_chunk = overlap_sentences
                    current_size = overlap_size
                else:
                    current_chunk = []
                    current_size = 0
                
                char_start += len(chunk_content) - current_size
                chunk_index += 1
            
            current_chunk.append(sentence)
            current_size += sentence_len + 1  # +1 for space
        
        # Add remaining chunk
        if current_chunk:
            chunk_content = " ".join(current_chunk)
            chunks.append({
                "content": chunk_content,
                "metadata": {
                    "chunk_index": chunk_index,
                    "char_start": char_start,
                    "char_end": char_start + len(chunk_content),
                    "char_count": len(chunk_content),
                    "sentence_count": len(current_chunk),
                    "chunk_size": self.chunk_size,
                    "strategy": "sentence_based"
                }
            })
        
        return chunks
    
    @staticmethod
    def _simple_sentence_split(text: str) -> List[str]:
        """Simple sentence splitting by common terminators"""
        import re
        # Split on . ! ? followed by space and capital letter
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in sentences if s.strip()]


class CodeChunker(TextChunker):
    """Specialized chunker for code that respects syntax boundaries"""
    
    def chunk_code(self, code: str, language: str = "python") -> List[Dict[str, Any]]:
        """
        Chunk code while trying to respect function/class boundaries
        
        Args:
            code: Source code to chunk
            language: Programming language (for future language-specific logic)
        
        Returns:
            List of code chunks
        """
        # For now, use line-based chunking that respects indentation
        lines = code.split('\n')
        chunks = []
        current_chunk_lines = []
        current_size = 0
        chunk_index = 0
        line_start = 0
        
        for line_idx, line in enumerate(lines):
            line_len = len(line) + 1  # +1 for newline
            
            # If adding this line exceeds chunk_size, save current chunk
            if current_size + line_len > self.chunk_size and current_chunk_lines:
                chunk_content = '\n'.join(current_chunk_lines)
                chunks.append({
                    "content": chunk_content,
                    "metadata": {
                        "chunk_index": chunk_index,
                        "line_start": line_start,
                        "line_end": line_idx,
                        "char_count": len(chunk_content),
                        "line_count": len(current_chunk_lines),
                        "chunk_size": self.chunk_size,
                        "language": language,
                        "strategy": "code_aware"
                    }
                })
                
                # Calculate overlap in lines
                if self.overlap > 0:
                    overlap_lines = []
                    overlap_size = 0
                    for oline in reversed(current_chunk_lines):
                        if overlap_size + len(oline) + 1 <= self.overlap:
                            overlap_lines.insert(0, oline)
                            overlap_size += len(oline) + 1
                        else:
                            break
                    current_chunk_lines = overlap_lines
                    current_size = overlap_size
                else:
                    current_chunk_lines = []
                    current_size = 0
                
                line_start = line_idx - len(current_chunk_lines)
                chunk_index += 1
            
            current_chunk_lines.append(line)
            current_size += line_len
        
        # Add remaining chunk
        if current_chunk_lines:
            chunk_content = '\n'.join(current_chunk_lines)
            chunks.append({
                "content": chunk_content,
                "metadata": {
                    "chunk_index": chunk_index,
                    "line_start": line_start,
                    "line_end": len(lines),
                    "char_count": len(chunk_content),
                    "line_count": len(current_chunk_lines),
                    "chunk_size": self.chunk_size,
                    "language": language,
                    "strategy": "code_aware"
                }
            })
        
        return chunks

