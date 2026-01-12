import Link from 'next/link';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { FileText, Search, BarChart3, Database } from 'lucide-react';

export default function Home() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-white dark:from-slate-950 dark:to-slate-900">
      <div className="container mx-auto px-4 py-16">
        <div className="text-center mb-16">
          <h1 className="text-5xl font-bold mb-4 bg-clip-text text-transparent bg-gradient-to-r from-blue-600 to-purple-600">
            PolyRAG
          </h1>
          <p className="text-xl text-slate-600 dark:text-slate-400 max-w-2xl mx-auto">
            Production-grade Multi-Retrieval RAG System with explainable results and comprehensive evaluation
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6 mb-12">
          <Link href="/ingest">
            <Card className="hover:shadow-lg transition-shadow cursor-pointer h-full">
              <CardHeader>
                <div className="flex items-center gap-2">
                  <FileText className="w-6 h-6 text-blue-600" />
                  <CardTitle>Ingest Documents</CardTitle>
                </div>
                <CardDescription>
                  Upload and process documents with automatic chunking and embedding generation
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  Go to Ingestion →
                </Button>
              </CardContent>
            </Card>
          </Link>

          <Link href="/query">
            <Card className="hover:shadow-lg transition-shadow cursor-pointer h-full">
              <CardHeader>
                <div className="flex items-center gap-2">
                  <Search className="w-6 h-6 text-purple-600" />
                  <CardTitle>Query System</CardTitle>
                </div>
                <CardDescription>
                  Ask questions and see semantic, keyword, or hybrid retrieval in action
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  Ask a Question →
                </Button>
              </CardContent>
            </Card>
          </Link>

          <Link href="/evaluation">
            <Card className="hover:shadow-lg transition-shadow cursor-pointer h-full">
              <CardHeader>
                <div className="flex items-center gap-2">
                  <BarChart3 className="w-6 h-6 text-green-600" />
                  <CardTitle>Evaluation</CardTitle>
                </div>
                <CardDescription>
                  View retrieval metrics, evaluation history, and system performance
                </CardDescription>
              </CardHeader>
              <CardContent>
                <Button variant="outline" className="w-full">
                  View Metrics →
                </Button>
              </CardContent>
            </Card>
          </Link>
        </div>

        <Card className="bg-slate-50 dark:bg-slate-900 border-2">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Database className="w-5 h-5" />
              Key Features
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid md:grid-cols-2 gap-4">
              <div>
                <h3 className="font-semibold mb-2">Multi-Retrieval Strategies</h3>
                <ul className="text-sm text-slate-600 dark:text-slate-400 space-y-1">
                  <li>• Semantic search (vector embeddings)</li>
                  <li>• Keyword search (BM25)</li>
                  <li>• Hybrid ranking (RRF + weighted fusion)</li>
                </ul>
              </div>
              <div>
                <h3 className="font-semibold mb-2">Explainable Results</h3>
                <ul className="text-sm text-slate-600 dark:text-slate-400 space-y-1">
                  <li>• See which retriever found each result</li>
                  <li>• Individual scores from each method</li>
                  <li>• Final ranking explanation</li>
                </ul>
              </div>
              <div>
                <h3 className="font-semibold mb-2">Production Ready</h3>
                <ul className="text-sm text-slate-600 dark:text-slate-400 space-y-1">
                  <li>• Type-safe Pydantic v2 schemas</li>
                  <li>• FastAPI with async support</li>
                  <li>• Swappable embedding models</li>
                </ul>
              </div>
              <div>
                <h3 className="font-semibold mb-2">Comprehensive Evaluation</h3>
                <ul className="text-sm text-slate-600 dark:text-slate-400 space-y-1">
                  <li>• Recall@K, Precision@K, MRR, MAP</li>
                  <li>• Offline RAG metrics</li>
                  <li>• Evaluation history tracking</li>
                </ul>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
