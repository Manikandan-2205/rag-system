import { Database } from "lucide-react";
import { ChatWindow } from "./components/ChatWindow";
import { HealthBadge } from "./components/HealthBadge";
import { KnowledgeBase } from "./components/KnowledgeBase";

export function App() {
  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900/80 px-5 py-3">
        <div className="flex items-center gap-2.5">
          <Database className="h-5 w-5 text-indigo-400" />
          <h1 className="text-base font-semibold tracking-tight text-slate-100">
            Production RAG System
          </h1>
          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">
            Neon + Weaviate
          </span>
        </div>
        <HealthBadge />
      </header>

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[360px_1fr]">
        <KnowledgeBase />
        <ChatWindow />
      </main>
    </div>
  );
}

export default App;
