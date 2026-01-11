"""
Example usage script to demonstrate PolyRAG capabilities
Run the API server first: uvicorn backend.main:app --reload
"""
import requests
import json
from uuid import UUID

BASE_URL = "http://localhost:8000/api"


def test_system():
    """Test system health"""
    print("\n=== Testing System Health ===")
    response = requests.get(f"{BASE_URL}/health")
    print(json.dumps(response.json(), indent=2))


def ingest_sample_document():
    """Ingest a sample document"""
    print("\n=== Ingesting Sample Document ===")
    
    document = {
        "title": "Introduction to RAG Systems",
        "content": """
        Retrieval-Augmented Generation (RAG) is a technique that enhances 
        large language models by providing them with relevant context from 
        a knowledge base. The RAG architecture consists of two main components: 
        a retriever and a generator.
        
        The retriever searches a document corpus to find relevant passages 
        based on the input query. This can be done using semantic search 
        (vector embeddings) or keyword search (BM25, TF-IDF).
        
        Hybrid search combines both semantic and keyword approaches for 
        better retrieval quality. This is especially useful when the query 
        contains both semantic intent and specific keywords.
        
        The generator takes the retrieved passages and the query to produce 
        a final answer. Modern RAG systems use techniques like reranking, 
        query expansion, and context compression to improve quality.
        """,
        "source": "example://rag-intro",
        "doc_type": "text"
    }
    
    response = requests.post(f"{BASE_URL}/ingest/", json=document)
    result = response.json()
    print(json.dumps(result, indent=2))
    return result["document_id"]


def query_semantic(query_text):
    """Test semantic search"""
    print(f"\n=== Semantic Search: '{query_text}' ===")
    
    query = {
        "query": query_text,
        "top_k": 3,
        "retrieval_mode": "semantic"
    }
    
    response = requests.post(f"{BASE_URL}/query/", json=query)
    result = response.json()
    
    print(f"Found {len(result['results'])} results in {result['retrieval_time_ms']:.2f}ms")
    for i, chunk in enumerate(result['results'], 1):
        print(f"\n{i}. Score: {chunk['final_score']:.3f}")
        print(f"   Content: {chunk['content'][:100]}...")


def query_keyword(query_text):
    """Test keyword search"""
    print(f"\n=== Keyword Search: '{query_text}' ===")
    
    query = {
        "query": query_text,
        "top_k": 3,
        "retrieval_mode": "keyword"
    }
    
    response = requests.post(f"{BASE_URL}/query/", json=query)
    result = response.json()
    
    print(f"Found {len(result['results'])} results in {result['retrieval_time_ms']:.2f}ms")
    for i, chunk in enumerate(result['results'], 1):
        print(f"\n{i}. Score: {chunk['final_score']:.3f}")
        print(f"   Content: {chunk['content'][:100]}...")


def query_hybrid(query_text):
    """Test hybrid search"""
    print(f"\n=== Hybrid Search: '{query_text}' ===")
    
    query = {
        "query": query_text,
        "top_k": 3,
        "retrieval_mode": "hybrid"
    }
    
    response = requests.post(f"{BASE_URL}/query/", json=query)
    result = response.json()
    
    print(f"Found {len(result['results'])} results in {result['retrieval_time_ms']:.2f}ms")
    print(f"Semantic: {result['semantic_count']}, Keyword: {result['keyword_count']}")
    
    for i, chunk in enumerate(result['results'], 1):
        print(f"\n{i}. Score: {chunk['final_score']:.3f}")
        print(f"   Sources: {[s['retriever'] for s in chunk['sources']]}")
        print(f"   Content: {chunk['content'][:100]}...")


def get_stats():
    """Get system statistics"""
    print("\n=== System Statistics ===")
    response = requests.get(f"{BASE_URL}/stats")
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    print("🚀 PolyRAG Example Usage")
    print("=" * 50)
    
    # Test system
    test_system()
    
    # Ingest document
    doc_id = ingest_sample_document()
    
    # Get stats
    get_stats()
    
    # Test different retrieval modes
    test_query = "What is RAG and how does it work?"
    
    query_semantic(test_query)
    query_keyword(test_query)
    query_hybrid(test_query)
    
    print("\n" + "=" * 50)
    print("✅ Example complete!")
    print("\nNext steps:")
    print("1. Visit http://localhost:8000/docs for API documentation")
    print("2. Try more queries with different retrieval modes")
    print("3. Run evaluations using the /api/eval/run endpoint")

