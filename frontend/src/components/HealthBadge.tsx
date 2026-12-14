import { useCallback, useEffect, useState } from "react";
import { Activity, RefreshCw } from "lucide-react";
import { fetchHealth } from "../api/ragApi";
import type { HealthResponse } from "../types/rag";

export function HealthBadge() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      setHealth({
        status: "degraded",
        neon: { ok: false, detail: "API unreachable" },
        weaviate: { ok: false, detail: "API unreachable" },
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), 30000);
    return () => clearInterval(timer);
  }, [refresh]);

  const neonOk = health?.neon.ok ?? false;
  const weaviateOk = health?.weaviate.ok ?? false;

  return (
    <div className="flex items-center gap-3 text-xs">
      <div className="flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1">
        <Activity className="h-3.5 w-3.5 text-slate-400" />
        <span
          className={`h-2 w-2 rounded-full ${neonOk ? "bg-emerald-400" : "bg-amber-400"}`}
          title={health?.neon.detail || "Checking Neon"}
        />
        <span className="text-slate-300">Neon</span>
      </div>

      <div className="flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1">
        <span
          className={`h-2 w-2 rounded-full ${weaviateOk ? "bg-emerald-400" : "bg-amber-400"}`}
          title={health?.weaviate.detail || "Checking Weaviate"}
        />
        <span className="text-slate-300">Weaviate</span>
      </div>

      <button
        type="button"
        onClick={() => void refresh()}
        disabled={loading}
        className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-slate-200 disabled:opacity-50"
        title="Refresh connection status"
      >
        <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
      </button>
    </div>
  );
}
