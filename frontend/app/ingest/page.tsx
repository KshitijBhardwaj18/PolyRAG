'use client';

import { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Input } from '@/components/ui/input';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { Upload, FileText, CheckCircle2, AlertCircle, Loader2 } from 'lucide-react';
import { ingestDocument, getDocuments } from '@/lib/api';

interface IngestedDoc {
  id: string;
  title: string;
  content_length: number;
  chunks_count: number;
  created_at: string;
}

export default function IngestPage() {
  const [text, setText] = useState('');
  const [title, setTitle] = useState('');
  const [loading, setLoading] = useState(false);
  const [success, setSuccess] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [documents, setDocuments] = useState<IngestedDoc[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(false);

  const handleIngest = async () => {
    if (!text.trim() || !title.trim()) {
      setError('Please provide both title and content');
      return;
    }

    setLoading(true);
    setError(null);
    setSuccess(false);

    try {
      const response = await ingestDocument(title, text);
      setResult(response);
      setSuccess(true);
      setText('');
      setTitle('');
      // Refresh document list
      loadDocuments();
    } catch (err: any) {
      setError(err.message || 'Failed to ingest document');
    } finally {
      setLoading(false);
    }
  };

  const loadDocuments = async () => {
    setLoadingDocs(true);
    try {
      const docs = await getDocuments();
      setDocuments(docs);
    } catch (err) {
      console.error('Failed to load documents:', err);
    } finally {
      setLoadingDocs(false);
    }
  };

  const loadSampleData = () => {
    setTitle('Introduction to RAG Systems');
    setText(`Retrieval-Augmented Generation (RAG) is a powerful technique that combines the strengths of retrieval-based and generative AI models. RAG systems work by first retrieving relevant information from a knowledge base, then using that information to generate accurate and contextually appropriate responses.

The key advantage of RAG is that it allows language models to access and utilize external knowledge without requiring the entire knowledge base to be encoded in the model's parameters. This makes RAG systems more efficient, updatable, and verifiable compared to purely generative approaches.

A typical RAG pipeline consists of several components:
1. Document ingestion and chunking
2. Embedding generation
3. Vector storage
4. Retrieval mechanisms (semantic, keyword, or hybrid)
5. Context assembly
6. Response generation

Hybrid retrieval, which combines semantic and keyword-based search, often provides the best results by leveraging both dense vector representations and sparse keyword matching.`);
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-white dark:from-slate-950 dark:to-slate-900">
      <div className="container mx-auto px-4 py-8">
        <div className="mb-8">
          <h1 className="text-4xl font-bold mb-2">Document Ingestion</h1>
          <p className="text-slate-600 dark:text-slate-400">
            Upload and process documents for retrieval
          </p>
        </div>

        <div className="grid lg:grid-cols-2 gap-6">
          {/* Ingestion Form */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Upload className="w-5 h-5" />
                Ingest New Document
              </CardTitle>
              <CardDescription>
                Paste your text content to be chunked, embedded, and stored
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="text-sm font-medium mb-2 block">Document Title</label>
                <Input
                  placeholder="e.g., Introduction to Machine Learning"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  disabled={loading}
                />
              </div>

              <div>
                <label className="text-sm font-medium mb-2 block">Content</label>
                <Textarea
                  placeholder="Paste your document content here..."
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  className="min-h-[300px] font-mono text-sm"
                  disabled={loading}
                />
              </div>

              <div className="flex gap-2">
                <Button
                  onClick={handleIngest}
                  disabled={loading || !text.trim() || !title.trim()}
                  className="flex-1"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <Upload className="w-4 h-4 mr-2" />
                      Ingest Document
                    </>
                  )}
                </Button>
                <Button
                  variant="outline"
                  onClick={loadSampleData}
                  disabled={loading}
                >
                  Load Sample
                </Button>
              </div>

              {error && (
                <div className="flex items-start gap-2 p-3 bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-800 rounded-lg">
                  <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                  <div className="text-sm text-red-800 dark:text-red-200">{error}</div>
                </div>
              )}

              {success && result && (
                <div className="space-y-3">
                  <div className="flex items-start gap-2 p-3 bg-green-50 dark:bg-green-950 border border-green-200 dark:border-green-800 rounded-lg">
                    <CheckCircle2 className="w-5 h-5 text-green-600 flex-shrink-0 mt-0.5" />
                    <div className="text-sm text-green-800 dark:text-green-200">
                      Document ingested successfully!
                    </div>
                  </div>

                  <Card className="bg-slate-50 dark:bg-slate-900">
                    <CardHeader>
                      <CardTitle className="text-base">Ingestion Results</CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-2 text-sm">
                      <div className="flex justify-between">
                        <span className="text-slate-600 dark:text-slate-400">Document ID:</span>
                        <code className="text-xs bg-slate-200 dark:bg-slate-800 px-2 py-1 rounded">
                          {result.document_id}
                        </code>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-600 dark:text-slate-400">Chunks Created:</span>
                        <Badge variant="secondary">{result.chunks_created}</Badge>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-600 dark:text-slate-400">Embeddings Generated:</span>
                        <Badge variant="secondary">{result.embeddings_generated}</Badge>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-600 dark:text-slate-400">Processing Time:</span>
                        <span className="font-mono">{result.processing_time_seconds?.toFixed(2)}s</span>
                      </div>
                    </CardContent>
                  </Card>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Documents List */}
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center gap-2">
                  <FileText className="w-5 h-5" />
                  Ingested Documents
                </CardTitle>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={loadDocuments}
                  disabled={loadingDocs}
                >
                  {loadingDocs ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    'Refresh'
                  )}
                </Button>
              </div>
              <CardDescription>
                View all documents in the system
              </CardDescription>
            </CardHeader>
            <CardContent>
              {documents.length === 0 && !loadingDocs && (
                <div className="text-center py-12 text-slate-500">
                  <FileText className="w-12 h-12 mx-auto mb-3 opacity-50" />
                  <p>No documents ingested yet</p>
                  <p className="text-sm mt-1">Start by ingesting your first document</p>
                </div>
              )}

              {loadingDocs && (
                <div className="text-center py-12">
                  <Loader2 className="w-8 h-8 mx-auto animate-spin text-slate-400" />
                </div>
              )}

              <div className="space-y-3">
                {documents.map((doc) => (
                  <Card key={doc.id} className="bg-slate-50 dark:bg-slate-900">
                    <CardContent className="p-4">
                      <div className="flex items-start justify-between mb-2">
                        <h3 className="font-medium">{doc.title}</h3>
                        <Badge variant="outline" className="text-xs">
                          {doc.chunks_count} chunks
                        </Badge>
                      </div>
                      <div className="text-xs text-slate-600 dark:text-slate-400 space-y-1">
                        <div>Content: {doc.content_length.toLocaleString()} characters</div>
                        <div>Created: {new Date(doc.created_at).toLocaleString()}</div>
                      </div>
                    </CardContent>
                  </Card>
                ))}
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Info Section */}
        <Card className="mt-6 bg-blue-50 dark:bg-blue-950 border-blue-200 dark:border-blue-800">
          <CardHeader>
            <CardTitle className="text-base">How Document Ingestion Works</CardTitle>
          </CardHeader>
          <CardContent className="text-sm space-y-2 text-slate-700 dark:text-slate-300">
            <p>
              <strong>1. Chunking:</strong> Documents are split into overlapping chunks (default: 500 chars with 100 char overlap)
            </p>
            <p>
              <strong>2. Embedding:</strong> Each chunk is converted to a vector embedding using a transformer model
            </p>
            <p>
              <strong>3. Storage:</strong> Chunks are stored in both a database (metadata) and vector store (embeddings)
            </p>
            <p>
              <strong>4. Indexing:</strong> BM25 index is built for keyword search capabilities
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

