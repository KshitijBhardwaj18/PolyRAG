'use client';

import { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Progress } from '@/components/ui/progress';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Search, Loader2, Zap, FileText, BarChart3, Info } from 'lucide-react';
import { queryDocuments } from '@/lib/api';

interface RetrievalSource {
  retriever: string;
  score: number;
  rank: number;
}

interface RetrievedChunk {
  chunk_id: string;
  content: string;
  score: number;
  document_title: string;
  chunk_index: number;
  metadata: Record<string, any>;
  retrieval_sources: RetrievalSource[];
}

interface QueryResult {
  query: string;
  retrieval_strategy: string;
  chunks: RetrievedChunk[];
  retrieval_time_seconds: number;
  explanation: {
    semantic_results: number;
    keyword_results: number;
    final_ranking_method: string;
    weights_used: Record<string, number>;
  };
}

export default function QueryPage() {
  const [query, setQuery] = useState('');
  const [strategy, setStrategy] = useState<'semantic' | 'keyword' | 'hybrid'>('hybrid');
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleQuery = async () => {
    if (!query.trim()) {
      setError('Please enter a query');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await queryDocuments(query, strategy, topK);
      setResult(response);
    } catch (err: any) {
      setError(err.message || 'Failed to execute query');
    } finally {
      setLoading(false);
    }
  };

  const loadSampleQuery = (sampleQuery: string) => {
    setQuery(sampleQuery);
  };

  const getRetrieverBadgeColor = (retriever: string) => {
    if (retriever === 'semantic') return 'bg-purple-100 text-purple-700 dark:bg-purple-900 dark:text-purple-300';
    if (retriever === 'keyword') return 'bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300';
    return 'bg-green-100 text-green-700 dark:bg-green-900 dark:text-green-300';
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-white dark:from-slate-950 dark:to-slate-900">
      <div className="container mx-auto px-4 py-8">
        <div className="mb-8">
          <h1 className="text-4xl font-bold mb-2">Query System</h1>
          <p className="text-slate-600 dark:text-slate-400">
            Search your documents using semantic, keyword, or hybrid retrieval
          </p>
        </div>

        {/* Query Input Section */}
        <Card className="mb-6">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Search className="w-5 h-5" />
              Ask a Question
            </CardTitle>
            <CardDescription>
              Enter your query and choose a retrieval strategy
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="text-sm font-medium mb-2 block">Query</label>
              <Input
                placeholder="e.g., How does hybrid retrieval work?"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleQuery()}
                disabled={loading}
                className="text-base"
              />
            </div>

            <div className="grid md:grid-cols-2 gap-4">
              <div>
                <label className="text-sm font-medium mb-2 block">Retrieval Strategy</label>
                <Select value={strategy} onValueChange={(v: any) => setStrategy(v)} disabled={loading}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="semantic">Semantic (Vector Search)</SelectItem>
                    <SelectItem value="keyword">Keyword (BM25)</SelectItem>
                    <SelectItem value="hybrid">Hybrid (Combined)</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div>
                <label className="text-sm font-medium mb-2 block">Top K Results</label>
                <Select value={topK.toString()} onValueChange={(v) => setTopK(parseInt(v))} disabled={loading}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="3">3</SelectItem>
                    <SelectItem value="5">5</SelectItem>
                    <SelectItem value="10">10</SelectItem>
                    <SelectItem value="15">15</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="flex gap-2">
              <Button
                onClick={handleQuery}
                disabled={loading || !query.trim()}
                className="flex-1"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Searching...
                  </>
                ) : (
                  <>
                    <Search className="w-4 h-4 mr-2" />
                    Search
                  </>
                )}
              </Button>
            </div>

            {/* Sample Queries */}
            <div className="pt-2">
              <p className="text-xs text-slate-600 dark:text-slate-400 mb-2">Try these sample queries:</p>
              <div className="flex flex-wrap gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => loadSampleQuery('What is RAG?')}
                  disabled={loading}
                >
                  What is RAG?
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => loadSampleQuery('How does hybrid retrieval work?')}
                  disabled={loading}
                >
                  Hybrid retrieval
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => loadSampleQuery('Explain semantic search')}
                  disabled={loading}
                >
                  Semantic search
                </Button>
              </div>
            </div>

            {error && (
              <div className="flex items-start gap-2 p-3 bg-red-50 dark:bg-red-950 border border-red-200 dark:border-red-800 rounded-lg">
                <Info className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                <div className="text-sm text-red-800 dark:text-red-200">{error}</div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Results Section */}
        {result && (
          <div className="space-y-6">
            {/* Retrieval Explanation */}
            <Card className="bg-slate-50 dark:bg-slate-900 border-2">
              <CardHeader>
                <CardTitle className="text-base flex items-center gap-2">
                  <Zap className="w-5 h-5" />
                  Retrieval Breakdown
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4 text-sm">
                  <div>
                    <div className="text-slate-600 dark:text-slate-400 mb-1">Strategy Used</div>
                    <Badge className={getRetrieverBadgeColor(result.retrieval_strategy)}>
                      {result.retrieval_strategy}
                    </Badge>
                  </div>
                  <div>
                    <div className="text-slate-600 dark:text-slate-400 mb-1">Results Found</div>
                    <div className="font-semibold text-lg">{result.chunks.length}</div>
                  </div>
                  <div>
                    <div className="text-slate-600 dark:text-slate-400 mb-1">Retrieval Time</div>
                    <div className="font-semibold text-lg">{result.retrieval_time_seconds.toFixed(3)}s</div>
                  </div>
                  <div>
                    <div className="text-slate-600 dark:text-slate-400 mb-1">Ranking Method</div>
                    <div className="font-medium text-sm">{result.explanation?.final_ranking_method || 'N/A'}</div>
                  </div>
                </div>

                {result.explanation && strategy === 'hybrid' && (
                  <div className="pt-4 border-t">
                    <div className="text-sm font-medium mb-3">Hybrid Fusion Details</div>
                    <div className="grid md:grid-cols-2 gap-4 text-sm">
                      <div>
                        <div className="text-slate-600 dark:text-slate-400 mb-2">Semantic Results</div>
                        <div className="flex items-center gap-2">
                          <Progress value={result.explanation.semantic_results * 10} className="flex-1" />
                          <span className="font-mono text-xs">{result.explanation.semantic_results}</span>
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-600 dark:text-slate-400 mb-2">Keyword Results</div>
                        <div className="flex items-center gap-2">
                          <Progress value={result.explanation.keyword_results * 10} className="flex-1" />
                          <span className="font-mono text-xs">{result.explanation.keyword_results}</span>
                        </div>
                      </div>
                    </div>
                    {result.explanation.weights_used && (
                      <div className="mt-3 text-xs text-slate-600 dark:text-slate-400">
                        Weights: Semantic {result.explanation.weights_used.semantic || 0.7} | 
                        Keyword {result.explanation.weights_used.keyword || 0.3}
                      </div>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Retrieved Chunks */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <FileText className="w-5 h-5" />
                  Retrieved Chunks ({result.chunks.length})
                </CardTitle>
                <CardDescription>
                  Chunks ranked by relevance with explainable retrieval sources
                </CardDescription>
              </CardHeader>
              <CardContent>
                {result.chunks.length === 0 ? (
                  <div className="text-center py-12 text-slate-500">
                    <FileText className="w-12 h-12 mx-auto mb-3 opacity-50" />
                    <p>No matching chunks found</p>
                    <p className="text-sm mt-1">Try a different query or retrieval strategy</p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {result.chunks.map((chunk, idx) => (
                      <Card key={chunk.chunk_id} className="bg-slate-50 dark:bg-slate-900">
                        <CardContent className="p-4">
                          <div className="flex items-start justify-between mb-3">
                            <div className="flex items-center gap-2">
                              <Badge variant="outline">#{idx + 1}</Badge>
                              <span className="text-sm font-medium">{chunk.document_title}</span>
                              <Badge variant="secondary" className="text-xs">
                                Chunk {chunk.chunk_index}
                              </Badge>
                            </div>
                            <div className="text-right">
                              <div className="text-lg font-bold text-blue-600 dark:text-blue-400">
                                {chunk.score.toFixed(3)}
                              </div>
                              <div className="text-xs text-slate-500">score</div>
                            </div>
                          </div>

                          <div className="text-sm text-slate-700 dark:text-slate-300 mb-3 leading-relaxed">
                            {chunk.content}
                          </div>

                          {chunk.retrieval_sources && chunk.retrieval_sources.length > 0 && (
                            <div className="pt-3 border-t">
                              <div className="text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
                                Retrieval Sources:
                              </div>
                              <div className="flex flex-wrap gap-2">
                                {chunk.retrieval_sources.map((source, sidx) => (
                                  <div
                                    key={sidx}
                                    className="text-xs px-2 py-1 rounded bg-white dark:bg-slate-800 border"
                                  >
                                    <span className={`font-medium ${
                                      source.retriever === 'semantic' ? 'text-purple-600' : 
                                      source.retriever === 'keyword' ? 'text-blue-600' : 'text-green-600'
                                    }`}>
                                      {source.retriever}
                                    </span>
                                    {' '}
                                    <span className="text-slate-500">
                                      rank:{source.rank} score:{source.score.toFixed(3)}
                                    </span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        )}

        {/* Info Section */}
        <Card className="mt-6 bg-blue-50 dark:bg-blue-950 border-blue-200 dark:border-blue-800">
          <CardHeader>
            <CardTitle className="text-base">Retrieval Strategies Explained</CardTitle>
          </CardHeader>
          <CardContent className="text-sm space-y-2 text-slate-700 dark:text-slate-300">
            <p>
              <strong>Semantic Search:</strong> Uses vector embeddings and cosine similarity to find semantically similar content
            </p>
            <p>
              <strong>Keyword Search:</strong> BM25 algorithm for traditional keyword matching with TF-IDF weighting
            </p>
            <p>
              <strong>Hybrid Search:</strong> Combines both methods using Reciprocal Rank Fusion (RRF) and weighted score fusion
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

