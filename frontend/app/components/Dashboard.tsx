"use client";

import { useCallback, useState } from "react";
import type { DecisionRecord, Shipment } from "@/lib/api";
import { ClosedLoop } from "./ClosedLoop";
import { DecisionLog } from "./DecisionLog";
import { Header, type TabId } from "./Header";
import { Prescriptions } from "./Prescriptions";
import { RiskQueue } from "./RiskQueue";
import { Toasts, type ToastMessage } from "./Toast";
import { fmtUsd } from "./ui";

export function Dashboard() {
  const [tab, setTab] = useState<TabId>("queue");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const [healthNonce, setHealthNonce] = useState(0);

  const notify = useCallback((kind: ToastMessage["kind"], title: string, body?: string) => {
    setToasts((prev) => [...prev.slice(-3), { id: Date.now() + Math.random(), kind, title, body }]);
  }, []);
  const dismiss = useCallback((id: number) => setToasts((prev) => prev.filter((t) => t.id !== id)), []);

  const onExecuted = useCallback(
    (d: DecisionRecord) =>
      notify(
        "success",
        `Decision #${d.decision_id} executed`,
        `${d.shipment_id}: ${d.label} · est. spend ${fmtUsd(d.estimated_cost)}. Track it in the Decision Log.`,
      ),
    [notify],
  );

  return (
    <div className="flex min-h-full flex-1 flex-col">
      <Header tab={tab} onTab={setTab} healthNonce={healthNonce} />
      <main
        id={`panel-${tab}`}
        role="tabpanel"
        aria-labelledby={`tab-${tab}`}
        className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8"
      >
        {tab === "queue" && (
          <RiskQueue
            selectedId={selectedId}
            onSelect={(s: Shipment) => setSelectedId(s.shipment_id)}
            onPrescribe={(s: Shipment) => {
              setSelectedId(s.shipment_id);
              setTab("prescriptions");
            }}
          />
        )}
        {tab === "prescriptions" && (
          <Prescriptions
            key={selectedId ?? "none"}
            shipmentId={selectedId}
            onGoQueue={() => setTab("queue")}
            onExecuted={onExecuted}
            onError={(title, body) => notify("error", title, body)}
          />
        )}
        {tab === "decisions" && <DecisionLog onNotify={notify} />}
        {tab === "loop" && <ClosedLoop onNotify={notify} onModelChanged={() => setHealthNonce((n) => n + 1)} />}
      </main>
      <footer className="border-t border-slate-800 px-4 py-4 text-center text-xs text-slate-500">
        SupplyPrescript · predict → prescribe → decide → evaluate → recalibrate
      </footer>
      <Toasts toasts={toasts} onDismiss={dismiss} />
    </div>
  );
}
