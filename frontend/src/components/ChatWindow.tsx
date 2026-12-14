import { useState } from "react";
import { ChevronDown, ChevronUp, RotateCcw, Send, Square } from "lucide-react";
import { useRagStream } from "../hooks/useRagStream";
import type { Citation } from "../types/rag";

function CitationList({ citations }: { citations: Citation[] }) {
  const [expanded, setExpanded] = useState(false);
  if (citations.length === 0) return null;

  return (
    <div className="mt-3 border-t border-slate-800 pt-2">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex items-center gap-1 text-xs font-medium text-indigo-400 hover:text-indigo-300"
      >
        {expanded ? (
          <ChevronUp className="h-3.5 w-3.5" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5" />
        )}
        <span>{citations.length} grounded source(s)</span>
      </button>

      {expanded && (
        <div className="mt-2 space-y-2">
          {citations.map((c) => (
            <div
              key={`${c.chunk_id}-${c.source_index}`}
              className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 text-xs"
            >
              <div className="flex items-center justify-between text-slate-300">
                <span className="font-semibold">
                  [Source {c.source_index}] {c.title}
                </span>
                <span className="text-[11px] text-slate-500">
                  chunk {c.chunk_index} · score {c.score.toFixed(3)}
                </span>
              </div>
              <p className="mt-1 whitespace-pre-wrap text-slate-400">{c.excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChatWindow() {
  const [input, setInput] = useState("");
  const {
    messages,
    isStreaming,
    error,
    sendMessage,
    stopStreaming,
    clearSession,
  } = useRagStream();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isStreaming) return;
    const prompt = input;
    setInput("");
    await sendMessage(prompt);
  };

  return (
    <section className="flex h-full flex-col bg-slate-950">
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Grounded RAG Chat
          </h2>
          <p className="text-xs text-slate-400">
            Symmetric hybrid retrieval with inline [Source N] citations
          </p>
        </div>
        <button
          type="button"
          onClick={clearSession}
          className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          New Chat
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {messages.length === 0 && (
          <div className="mx-auto mt-16 max-w-md rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center">
            <p className="text-sm font-medium text-slate-200">
              Ask a question about your indexed documents
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Answers are strictly grounded in top-K hybrid search results from
              Weaviate Cloud.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex ${
              msg.role === "user" ? "justify-end" : "justify-start"
            }`}
          >
            <div
              className={`max-w-3xl rounded-2xl px-4 py-3 text-sm ${
                msg.role === "user"
                  ? "bg-indigo-600 text-white"
                  : "border border-slate-800 bg-slate-900 text-slate-100"
              }`}
            >
              <div className="whitespace-pre-wrap leading-relaxed">
                {msg.content || (msg.isStreaming ? "Thinking..." : "")}
              </div>
              {msg.role === "assistant" && (
                <CitationList citations={msg.citations} />
              )}
            </div>
          </div>
        ))}

        {error && (
          <div className="rounded-lg border border-rose-800 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-300">
            {error}
          </div>
        )}
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 bg-slate-900/40 p-4"
      >
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a grounded question..."
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={stopStreaming}
              className="flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-rose-500"
            >
              <Square className="h-4 w-4" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              Send
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
