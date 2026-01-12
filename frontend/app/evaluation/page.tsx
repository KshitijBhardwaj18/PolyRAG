'use client';

import { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { BarChart3, Loader2, Upload, CheckCircle2, AlertCircle, TrendingUp } from 'lucide-react';
import { evaluateRetrieval } from '@/lib/api';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, LineChart, Line } from 'recharts';

interface EvaluationResult {
  strategy: string;
  metrics: {
    recall_at_k: number;
    precision_at_k: number;
    mrr: number;
    map: number;
    f1_score: number;
  };
  per_query_results: Array<{
    query: string;
    recall: number;
    precision: number;
    reciprocal_rank: number;
  }>;
  total_queries: number;
  average_retrieval_time: number;
}

const SAMPLE_DATASET = `[
  {
    "query": "What is RAG?",
    "relevant_chunks": ["chunk_1", "chunk_3"]
  },
  {
    "query": "How does hybrid retrieval work?",
    "relevant_chunks": ["chunk_5", "chunk_7", "chunk_9"]
  },
  {
    "query": "Explain semantic search",
    "relevant_chunks": ["chunk_2", "chunk_4"]
  }
]`;

export default function EvaluationPage() {
  const [dataset, setDataset] = useState('');
  const [strategy, setStrategy] = useState<'semantic' | 'keyword' | 'hybrid'>('hybrid');
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<EvaluationResult[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);

  const handleEvaluate = async () => {
    if (!dataset.trim()) {
      setError('Please provide an evaluation dataset');
      return;
    }

    setLoading(true);
    setError(null);
    setSuccess(false);

    try {
      const parsedDataset = JSON.parse(dataset);
      const response = await evaluateRetrieval(parsedDataset, strategy, topK);
      setResults(prev => [...prev, response]);
      setSuccess(true);
    } catch (err: any) {
      setError(err.message || 'Failed to run evaluation');
    } finally {
      setLoading(false);
    }
  };

  const loadSampleDataset = () => {
    setDataset(SAMPLE_DATASET);
  };

  const clearResults = () => {
    setResults([]);
    setSuccess(false);
  };

  // Prepare data for comparison chart
  const comparisonData = results.map(r => ({
    strategy: r.strategy,
    'Recall@K': (r.metrics.recall_at_k * 100).toFixed(1),
    'Precision@K': (r.metrics.precision_at_k * 100).toFixed(1),
    'MRR': (r.metrics.mrr * 100).toFixed(1),
    'MAP': (r.metrics.map * 100).toFixed(1),
    'F1 Score': (r.metrics.f1_score * 100).toFixed(1),
  }));

  // Prepare data for radar chart
  const radarData = results.length > 0 ? [
    {
      metric: 'Recall@K',
      ...Object.fromEntries(results.map(r => [r.strategy, (r.metrics.recall_at_k * 100).toFixed(1)]))
    },
    {
      metric: 'Precision@K',
      ...Object.fromEntries(results.map(r => [r.strategy, (r.metrics.precision_at_k * 100).toFixed(1)]))
    },
    {
      metric: 'MRR',
      ...Object.fromEntries(results.map(r => [r.strategy, (r.metrics.mrr * 100).toFixed(1)]))
    },
    {
      metric: 'MAP',
      ...Object.fromEntries(results.map(r => [r.strategy, (r.metrics.map * 100).toFixed(1)]))
    },
    {
      metric: 'F1',
      ...Object.fromEntries(results.map(r => [r.strategy, (r.metrics.f1_score * 100).toFixed(1)]))
    },
  ] : [];

  const getStrategyColor = (strategy: string) => {
    if (strategy === 'semantic') return '#8b5cf6'; // purple
    if (strategy === 'keyword') return '#3b82f6'; // blue
    return '#10b981'; // green
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-white dark:from-slate-950 dark:to-slate-900">
      <div className="container mx-auto px-4 py-8">
        <div className="mb-8">
          <h1 className="text-4xl font-bold mb-2">Evaluation Dashboard</h1>
          <p className="text-slate-600 dark:text-slate-400">
            Measure and compare retrieval performance across different strategies
          </p>
        </div>

        <div className="grid lg:grid-cols-3 gap-6 mb-6">
          {/* Evaluation Input */}
          <Card className="lg:col-span-2">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Upload className="w-5 h-5" />
                Run Evaluation
              </CardTitle>
              <CardDescription>
                Provide a test dataset with queries and relevant chunk IDs
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="text-sm font-medium mb-2 block">Evaluation Dataset (JSON)</label>
                <Textarea
                  placeholder="Paste your evaluation dataset..."
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                  className="min-h-[200px] font-mono text-xs"
                  disabled={loading}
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
                      <SelectItem value="semantic">Semantic</SelectItem>
                      <SelectItem value="keyword">Keyword</SelectItem>
                      <SelectItem value="hybrid">Hybrid</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div>
                  <label className="text-sm font-medium mb-2 block">Top K</label>
                  <Select value={topK.toString()} onValueChange={(v) => setTopK(parseInt(v))} disabled={loading}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="3">3</SelectItem>
                      <SelectItem value="5">5</SelectItem>
                      <SelectItem value="10">10</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>

              <div className="flex gap-2">
                <Button
                  onClick={handleEvaluate}
                  disabled={loading || !dataset.trim()}
                  className="flex-1"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                      Evaluating...
                    </>
                  ) : (
                    <>
                      <BarChart3 className="w-4 h-4 mr-2" />
                      Run Evaluation
                    </>
                  )}
                </Button>
                <Button
                  variant="outline"
                  onClick={loadSampleDataset}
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

              {success && (
                <div className="flex items-start gap-2 p-3 bg-green-50 dark:bg-green-950 border border-green-200 dark:border-green-800 rounded-lg">
                  <CheckCircle2 className="w-5 h-5 text-green-600 flex-shrink-0 mt-0.5" />
                  <div className="text-sm text-green-800 dark:text-green-200">
                    Evaluation completed successfully!
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Quick Stats */}
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Evaluation History</CardTitle>
              <CardDescription>Total runs: {results.length}</CardDescription>
            </CardHeader>
            <CardContent>
              {results.length === 0 ? (
                <div className="text-center py-8 text-slate-500">
                  <BarChart3 className="w-12 h-12 mx-auto mb-3 opacity-50" />
                  <p className="text-sm">No evaluations yet</p>
                </div>
              ) : (
                <div className="space-y-3">
                  {results.slice().reverse().map((result, idx) => (
                    <Card key={idx} className="bg-slate-50 dark:bg-slate-900">
                      <CardContent className="p-3">
                        <div className="flex items-center justify-between mb-2">
                          <Badge style={{ backgroundColor: getStrategyColor(result.strategy) }}>
                            {result.strategy}
                          </Badge>
                          <span className="text-xs text-slate-500">K={topK}</span>
                        </div>
                        <div className="space-y-1 text-xs">
                          <div className="flex justify-between">
                            <span className="text-slate-600 dark:text-slate-400">Recall@K:</span>
                            <span className="font-mono">{(result.metrics.recall_at_k * 100).toFixed(1)}%</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-600 dark:text-slate-400">Precision@K:</span>
                            <span className="font-mono">{(result.metrics.precision_at_k * 100).toFixed(1)}%</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-600 dark:text-slate-400">MRR:</span>
                            <span className="font-mono">{(result.metrics.mrr * 100).toFixed(1)}%</span>
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  ))}
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={clearResults}
                    className="w-full"
                  >
                    Clear History
                  </Button>
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Metrics Visualization */}
        {results.length > 0 && (
          <div className="space-y-6">
            <Tabs defaultValue="comparison" className="w-full">
              <TabsList className="grid w-full grid-cols-3 mb-6">
                <TabsTrigger value="comparison">Comparison</TabsTrigger>
                <TabsTrigger value="radar">Radar View</TabsTrigger>
                <TabsTrigger value="detailed">Detailed</TabsTrigger>
              </TabsList>

              <TabsContent value="comparison">
                <Card>
                  <CardHeader>
                    <CardTitle>Strategy Comparison</CardTitle>
                    <CardDescription>
                      Compare retrieval metrics across different strategies
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={400}>
                      <BarChart data={comparisonData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="strategy" />
                        <YAxis label={{ value: 'Score (%)', angle: -90, position: 'insideLeft' }} />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="Recall@K" fill="#8b5cf6" />
                        <Bar dataKey="Precision@K" fill="#3b82f6" />
                        <Bar dataKey="MRR" fill="#10b981" />
                        <Bar dataKey="MAP" fill="#f59e0b" />
                        <Bar dataKey="F1 Score" fill="#ef4444" />
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </TabsContent>

              <TabsContent value="radar">
                <Card>
                  <CardHeader>
                    <CardTitle>Radar Chart Analysis</CardTitle>
                    <CardDescription>
                      Multi-dimensional view of retrieval performance
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={400}>
                      <RadarChart data={radarData}>
                        <PolarGrid />
                        <PolarAngleAxis dataKey="metric" />
                        <PolarRadiusAxis angle={90} domain={[0, 100]} />
                        {results.map((result, idx) => (
                          <Radar
                            key={idx}
                            name={result.strategy}
                            dataKey={result.strategy}
                            stroke={getStrategyColor(result.strategy)}
                            fill={getStrategyColor(result.strategy)}
                            fillOpacity={0.3}
                          />
                        ))}
                        <Legend />
                        <Tooltip />
                      </RadarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </TabsContent>

              <TabsContent value="detailed">
                <div className="space-y-4">
                  {results.map((result, idx) => (
                    <Card key={idx}>
                      <CardHeader>
                        <div className="flex items-center justify-between">
                          <CardTitle className="text-lg flex items-center gap-2">
                            <Badge style={{ backgroundColor: getStrategyColor(result.strategy) }}>
                              {result.strategy}
                            </Badge>
                            Detailed Metrics
                          </CardTitle>
                          <div className="text-sm text-slate-600 dark:text-slate-400">
                            {result.total_queries} queries | Avg time: {result.average_retrieval_time?.toFixed(3)}s
                          </div>
                        </div>
                      </CardHeader>
                      <CardContent>
                        <div className="grid md:grid-cols-5 gap-4 mb-6">
                          <Card className="bg-purple-50 dark:bg-purple-950/20">
                            <CardContent className="p-4 text-center">
                              <div className="text-2xl font-bold text-purple-600 dark:text-purple-400">
                                {(result.metrics.recall_at_k * 100).toFixed(1)}%
                              </div>
                              <div className="text-xs text-slate-600 dark:text-slate-400 mt-1">Recall@K</div>
                            </CardContent>
                          </Card>
                          <Card className="bg-blue-50 dark:bg-blue-950/20">
                            <CardContent className="p-4 text-center">
                              <div className="text-2xl font-bold text-blue-600 dark:text-blue-400">
                                {(result.metrics.precision_at_k * 100).toFixed(1)}%
                              </div>
                              <div className="text-xs text-slate-600 dark:text-slate-400 mt-1">Precision@K</div>
                            </CardContent>
                          </Card>
                          <Card className="bg-green-50 dark:bg-green-950/20">
                            <CardContent className="p-4 text-center">
                              <div className="text-2xl font-bold text-green-600 dark:text-green-400">
                                {(result.metrics.mrr * 100).toFixed(1)}%
                              </div>
                              <div className="text-xs text-slate-600 dark:text-slate-400 mt-1">MRR</div>
                            </CardContent>
                          </Card>
                          <Card className="bg-amber-50 dark:bg-amber-950/20">
                            <CardContent className="p-4 text-center">
                              <div className="text-2xl font-bold text-amber-600 dark:text-amber-400">
                                {(result.metrics.map * 100).toFixed(1)}%
                              </div>
                              <div className="text-xs text-slate-600 dark:text-slate-400 mt-1">MAP</div>
                            </CardContent>
                          </Card>
                          <Card className="bg-red-50 dark:bg-red-950/20">
                            <CardContent className="p-4 text-center">
                              <div className="text-2xl font-bold text-red-600 dark:text-red-400">
                                {(result.metrics.f1_score * 100).toFixed(1)}%
                              </div>
                              <div className="text-xs text-slate-600 dark:text-slate-400 mt-1">F1 Score</div>
                            </CardContent>
                          </Card>
                        </div>

                        {result.per_query_results && result.per_query_results.length > 0 && (
                          <div>
                            <h3 className="font-medium mb-3">Per-Query Results</h3>
                            <div className="space-y-2">
                              {result.per_query_results.map((qr, qidx) => (
                                <Card key={qidx} className="bg-slate-50 dark:bg-slate-900">
                                  <CardContent className="p-3">
                                    <div className="text-sm font-medium mb-2">{qr.query}</div>
                                    <div className="grid grid-cols-3 gap-2 text-xs">
                                      <div>
                                        <span className="text-slate-600 dark:text-slate-400">Recall:</span>{' '}
                                        <span className="font-mono">{(qr.recall * 100).toFixed(0)}%</span>
                                      </div>
                                      <div>
                                        <span className="text-slate-600 dark:text-slate-400">Precision:</span>{' '}
                                        <span className="font-mono">{(qr.precision * 100).toFixed(0)}%</span>
                                      </div>
                                      <div>
                                        <span className="text-slate-600 dark:text-slate-400">RR:</span>{' '}
                                        <span className="font-mono">{qr.reciprocal_rank.toFixed(2)}</span>
                                      </div>
                                    </div>
                                  </CardContent>
                                </Card>
                              ))}
                            </div>
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  ))}
                </div>
              </TabsContent>
            </Tabs>
          </div>
        )}

        {/* Info Section */}
        <Card className="mt-6 bg-blue-50 dark:bg-blue-950 border-blue-200 dark:border-blue-800">
          <CardHeader>
            <CardTitle className="text-base">Evaluation Metrics Explained</CardTitle>
          </CardHeader>
          <CardContent className="text-sm space-y-2 text-slate-700 dark:text-slate-300">
            <p>
              <strong>Recall@K:</strong> Proportion of relevant documents retrieved in top K results
            </p>
            <p>
              <strong>Precision@K:</strong> Proportion of retrieved documents that are relevant
            </p>
            <p>
              <strong>MRR (Mean Reciprocal Rank):</strong> Average of reciprocal ranks of first relevant result
            </p>
            <p>
              <strong>MAP (Mean Average Precision):</strong> Mean of average precision scores across queries
            </p>
            <p>
              <strong>F1 Score:</strong> Harmonic mean of precision and recall
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

