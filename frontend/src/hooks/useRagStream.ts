import { useCallback, useRef, useState } from "react";
import { streamChat } from "../api/ragApi";
import type { ChatMessage, Citation } from "../types/rag";

export function useRagStream() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const sendMessage = useCallback(
    async (query: string) => {
      const trimmed = query.trim();
      if (!trimmed || isStreaming) return;

      setError(null);
      setIsStreaming(true);

      const userId = crypto.randomUUID();
      const assistantId = crypto.randomUUID();

      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: trimmed, citations: [] },
        {
          id: assistantId,
          role: "assistant",
          content: "",
          citations: [],
          isStreaming: true,
        },
      ]);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamChat(
          trimmed,
          sessionId,
          {
            onSession: (id) => setSessionId(id),
            onCitations: (citations: Citation[]) => {
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantId ? { ...m, citations } : m))
              );
            },
            onToken: (token: string) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, content: m.content + token } : m
                )
              );
            },
            onDone: () => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, isStreaming: false } : m
                )
              );
            },
            onError: (msg: string) => {
              setError(msg);
            },
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setError((err as Error).message || "Failed to stream response");
        }
      } finally {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, isStreaming: false } : m
          )
        );
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [isStreaming, sessionId]
  );

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const clearSession = useCallback(() => {
    abortRef.current?.abort();
    setMessages([]);
    setSessionId(null);
    setError(null);
  }, []);

  return {
    messages,
    sessionId,
    isStreaming,
    error,
    sendMessage,
    stopStreaming,
    clearSession,
  };
}
