export interface ServiceStatus {
  ok: boolean;
  detail: string;
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  neon: ServiceStatus;
  weaviate: ServiceStatus;
}

export interface DocumentRecord {
  id: string;
  title: string;
  source_uri: string | null;
  status: "processing" | "indexed" | "failed" | string;
  embedding_model: string;
  chunk_count: number;
  error_message: string | null;
  created_at: string;
}

export interface IngestDocumentPayload {
  title: string;
  content: string;
  source_uri?: string | null;
  tenant_id?: string;
}

export interface IngestDocumentResponse {
  document: DocumentRecord;
  deduplicated: boolean;
}

export interface Citation {
  source_index: number;
  document_id: string;
  chunk_id: string;
  chunk_index: number;
  title: string;
  source_uri: string | null;
  excerpt: string;
  score: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  isStreaming?: boolean;
}
