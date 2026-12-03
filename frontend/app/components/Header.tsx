"use client";

import { useEffect } from "react";
import { API_BASE_URL, api } from "@/lib/api";
import { STATUS, Spinner } from "./ui";
import { useApi } from "./useApi";

export type TabId = "queue" | "prescriptions" | "decisions" | "loop";

export const TABS: { id: TabId; label: string }[] = [
  { id: "queue", label: "Risk Queue" },
  { id: "prescriptions", label: "Prescriptions" },
  { id: "decisions", label: "Decision Log" },
  { id: "loop", label: "Closed Loop / ROI" },
];

export function Header({
  tab,
  onTab,
  healthNonce,
}: {
  tab: TabId;
  onTab: (t: TabId) => void;
  healthNonce: number;
}) {
  const health = useApi(() => api.health(), `health-${healthNonce}`);
  const { reload } = health;

  useEffect(() => {
    const id = window.setInterval(reload, 30000);
    return () => window.clearInterval(id);
  }, [reload]);

  let apiStatus: { color: string; icon: string; text: string };
  let modelStatus: { color: string; icon: string; text: string } | null = null;
  if (health.error && !health.loading) {
    apiStatus = { color: STATUS.critical, icon: "✕", text: "API offline" };
  } else if (!health.data) {
    apiStatus = { color: "#94a3b8", icon: "…", text: "Checking API" };
  } else {
    apiStatus = { color: STATUS.good, icon: "✓", text: "API online" };
    modelStatus = health.data.model_loaded
      ? { color: STATUS.good, icon: "✓", text: `Model ${health.data.model_version ?? "loaded"}` }
      : { color: STATUS.warning, icon: "!", text: "Model not trained" };
  }

  return (
    <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur supports-[backdrop-filter]:bg-slate-950/70">
      <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 pt-5 sm:px-6 lg:px-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.25em] text-cyan-400">SupplyPrescript</p>
            <h1 className="text-xl font-bold text-white sm:text-2xl">Closed-Loop Prescriptive Analytics</h1>
            <p className="text-sm text-slate-400">Review AI recommendations, execute decisions, learn from outcomes.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs" aria-live="polite">
            <StatusPill {...apiStatus} title={API_BASE_URL} />
            {modelStatus && <StatusPill {...modelStatus} />}
            {typeof health.data?.shipments === "number" && (
              <StatusPill
                color="#22d3ee"
                icon="■"
                text={`${health.data.shipments.toLocaleString()} shipments`}
                title="Shipments in the database"
              />
            )}
            {typeof health.data?.pending_decisions === "number" && (
              <StatusPill
                color={health.data.pending_decisions > 0 ? STATUS.warning : STATUS.good}
                icon="●"
                text={`${health.data.pending_decisions.toLocaleString()} pending`}
                title="Decisions awaiting an outcome"
              />
            )}
            <button
              type="button"
              onClick={reload}
              className="rounded-full border border-slate-700 px-2.5 py-1 text-slate-300 hover:border-cyan-500 hover:text-cyan-200"
              aria-label="Refresh API status"
            >
              {health.loading ? <Spinner label="Checking status" /> : "↻"}
            </button>
          </div>
        </div>
        {health.data && !health.data.model_loaded && (
          <p role="alert" className="rounded-lg border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-100">
            The delay model is not trained. Run <code className="font-mono">python -m ml.train_model</code> from the repo
            root (or use “Retrain now” on the Closed Loop tab) to enable predictions.
          </p>
        )}
        <nav aria-label="Dashboard sections" className="-mb-px flex gap-1 overflow-x-auto" role="tablist">
          {TABS.map((t) => {
            const active = t.id === tab;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={active}
                aria-controls={`panel-${t.id}`}
                onClick={() => onTab(t.id)}
                className={`whitespace-nowrap border-b-2 px-3 py-2.5 text-sm font-medium transition focus-visible:outline-2 focus-visible:outline-cyan-400 ${
                  active
                    ? "border-cyan-400 text-cyan-300"
                    : "border-transparent text-slate-400 hover:border-slate-600 hover:text-slate-200"
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}

function StatusPill({ color, icon, text, title }: { color: string; icon: string; text: string; title?: string }) {
  return (
    <span
      title={title}
      className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200"
    >
      <span aria-hidden="true" className="font-bold" style={{ color }}>
        {icon}
      </span>
      {text}
    </span>
  );
}
