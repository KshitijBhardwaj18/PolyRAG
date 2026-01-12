import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';
import Link from 'next/link';
import { Button } from '@/components/ui/button';

const inter = Inter({ subsets: ['latin'] });

export const metadata: Metadata = {
  title: 'PolyRAG - Multi-Retrieval RAG System',
  description: 'Production-grade RAG system with semantic, keyword, and hybrid retrieval',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <nav className="border-b bg-white dark:bg-slate-950">
          <div className="container mx-auto px-4 py-4 flex items-center justify-between">
            <Link href="/" className="flex items-center gap-2">
              <div className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-600 to-purple-600">
                PolyRAG
              </div>
            </Link>
            <div className="flex items-center gap-4">
              <Link href="/ingest">
                <Button variant="ghost">Ingest</Button>
              </Link>
              <Link href="/query">
                <Button variant="ghost">Query</Button>
              </Link>
              <Link href="/evaluation">
                <Button variant="ghost">Evaluation</Button>
              </Link>
            </div>
          </div>
        </nav>
        {children}
      </body>
    </html>
  );
}
