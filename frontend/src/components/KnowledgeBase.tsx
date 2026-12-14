import { useCallback, useEffect, useState } from "react";
import { FileText, Plus, Trash2, Upload } from "lucide-react";
import { deleteDocument, ingestDocument, listDocuments } from "../api/ragApi";
import type { DocumentRecord } from "../types/rag";

export function KnowledgeBase() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [title, setTitle] = useState("");
  const [sourceUri, setSourceUri] = useState("");
  const [content, setContent] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadDocuments = useCallback(async () => {
    try {
      const docs = await listDocuments();
      setDocuments(docs);
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    if (!title.trim()) {
      setTitle(file.name);
    }
    setContent(text);
    e.target.value = "";
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;

    setSubmitting(true);
    setError(null);
    setStatusMessage(null);
    try {
      const res = await ingestDocument({
        title: title.trim(),
        content: content.trim(),
        source_uri: sourceUri.trim() || null,
      });
      setStatusMessage(
        res.deduplicated
          ? `Already indexed (deduplicated): ${res.document.title}`
          : `Indexed ${res.document.chunk_count} chunks for "${res.document.title}"`
      );
      setTitle("");
      setSourceUri("");
      setContent("");
      await loadDocuments();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await deleteDocument(id);
      setDocuments((prev) => prev.filter((doc) => doc.id !== id));
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <aside className="flex h-full flex-col border-r border-slate-800 bg-slate-900/50">
      <div className="border-b border-slate-800 px-4 py-3">
        <h2 className="text-sm font-semibold text-slate-100">Knowledge Base</h2>
        <p className="text-xs text-slate-400">
          Ingest text or markdown into Neon + Weaviate
        </p>
      </div>

      <form onSubmit={handleIngest} className="space-y-2.5 border-b border-slate-800 p-4">
        <div className="flex items-center justify-between gap-2">
          <input
            type="text"
            placeholder="Document title"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            required
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <label
            className="flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
            title="Load .txt or .md file"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>File</span>
            <input
              type="file"
              accept=".txt,.md,.markdown,.json,.csv"
              onChange={(e) => void handleFileUpload(e)}
              className="hidden"
            />
          </label>
        </div>

        <input
          type="text"
          placeholder="Source URI (optional)"
          value={sourceUri}
          onChange={(e) => setSourceUri(e.target.value)}
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <textarea
          rows={4}
          placeholder="Paste document content..."
          value={content}
          onChange={(e) => setContent(e.target.value)}
          required
          className="w-full resize-none rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <button
          type="submit"
          disabled={submitting}
          className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
        >
          <Plus className="h-3.5 w-3.5" />
          {submitting ? "Indexing..." : "Ingest Document"}
        </button>

        {statusMessage && (
          <p className="rounded-md bg-emerald-950/60 px-2.5 py-1.5 text-xs text-emerald-300">
            {statusMessage}
          </p>
        )}
        {error && (
          <p className="rounded-md bg-rose-950/60 px-2.5 py-1.5 text-xs text-rose-300">
            {error}
          </p>
        )}
      </form>

      <div className="flex-1 space-y-2 overflow-y-auto p-4">
        {documents.length === 0 ? (
          <p className="text-xs text-slate-500">No documents indexed yet.</p>
        ) : (
          documents.map((doc) => (
            <div
              key={doc.id}
              className="flex items-start justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/80 p-2.5"
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                  <p className="truncate text-xs font-medium text-slate-200">
                    {doc.title}
                  </p>
                </div>
                <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-400">
                  <span
                    className={`rounded px-1.5 py-0.5 font-medium ${
                      doc.status === "indexed"
                        ? "bg-emerald-950 text-emerald-300"
                        : doc.status === "failed"
                        ? "bg-rose-950 text-rose-300"
                        : "bg-amber-950 text-amber-300"
                    }`}
                  >
                    {doc.status}
                  </span>
                  <span>{doc.chunk_count} chunks</span>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void handleDelete(doc.id)}
                className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-rose-400"
                title="Delete document"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
