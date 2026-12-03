"use client";

import { useEffect } from "react";

export interface ToastMessage {
  id: number;
  kind: "success" | "error";
  title: string;
  body?: string;
}

export function Toasts({ toasts, onDismiss }: { toasts: ToastMessage[]; onDismiss: (id: number) => void }) {
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed inset-x-4 bottom-4 z-50 flex flex-col items-end gap-2 sm:inset-x-auto sm:right-6"
    >
      {toasts.map((t) => (
        <ToastItem key={t.id} toast={t} onDismiss={onDismiss} />
      ))}
    </div>
  );
}

function ToastItem({ toast, onDismiss }: { toast: ToastMessage; onDismiss: (id: number) => void }) {
  useEffect(() => {
    const id = window.setTimeout(() => onDismiss(toast.id), 7000);
    return () => window.clearTimeout(id);
  }, [toast.id, onDismiss]);

  const ok = toast.kind === "success";
  return (
    <div
      role={ok ? "status" : "alert"}
      className={`pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-xl border p-4 shadow-2xl ${
        ok ? "border-emerald-500/50 bg-slate-900 text-emerald-50" : "border-red-500/50 bg-slate-900 text-red-50"
      }`}
    >
      <span aria-hidden="true" className={`mt-0.5 font-bold ${ok ? "text-emerald-400" : "text-red-400"}`}>
        {ok ? "✓" : "✕"}
      </span>
      <div className="flex-1">
        <p className="text-sm font-semibold">{toast.title}</p>
        {toast.body && <p className="mt-0.5 text-sm text-slate-300">{toast.body}</p>}
      </div>
      <button
        type="button"
        onClick={() => onDismiss(toast.id)}
        className="text-slate-400 hover:text-white"
        aria-label="Dismiss notification"
      >
        ×
      </button>
    </div>
  );
}
