"use client";

import { useState, type FormEvent } from "react";
import { api, errorMessage, type DecisionRecord, type DecisionStatus } from "@/lib/api";
import {
  Button,
  EmptyState,
  ErrorState,
  Field,
  LoadingState,
  Panel,
  STATUS,
  Spinner,
  fmtDate,
  fmtDays,
  fmtUsd,
  inputClass,
} from "./ui";
import { useApi } from "./useApi";

export function DecisionLog({
  onNotify,
}: {
  onNotify: (kind: "success" | "error", title: string, body?: string) => void;
}) {
  const [filter, setFilter] = useState<"all" | DecisionStatus>("all");
  const { data, error, loading, reload } = useApi(
    () => api.decisions(filter === "all" ? undefined : filter),
    `decisions-${filter}`,
  );
  const [targetId, setTargetId] = useState<string>("");
  const [cost, setCost] = useState("");
  const [delay, setDelay] = useState("");
  const [saving, setSaving] = useState(false);
  const [formErr, setFormErr] = useState<string | null>(null);

  // The server applies the status filter; the client-side check only hides stale rows while a refetch is in flight.
  const rows = (data ?? []).filter((d) => filter === "all" || d.status === filter);
  const pending = (data ?? []).filter((d) => d.status === "pending");

  function pick(d: DecisionRecord) {
    setTargetId(String(d.decision_id));
    setCost(String(Math.round(d.estimated_cost)));
    setDelay(String(d.expected_delay_days));
    setFormErr(null);
    document.getElementById("outcome-form")?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const id = Number(targetId);
    const c = Number(cost);
    const dl = Number(delay);
    if (!targetId || !Number.isInteger(id)) return setFormErr("Choose a decision.");
    if (cost.trim() === "" || !Number.isFinite(c) || c < 0) return setFormErr("Actual cost must be a non-negative number.");
    if (delay.trim() === "" || !Number.isFinite(dl) || dl < 0)
      return setFormErr("Actual delay must be a non-negative number of days.");
    setSaving(true);
    setFormErr(null);
    try {
      const d = await api.recordOutcome(id, c, dl);
      onNotify(
        "success",
        `Outcome recorded for decision #${d.decision_id}`,
        d.savings !== null ? `Savings vs baseline: ${fmtUsd(d.savings)}` : undefined,
      );
      setTargetId("");
      setCost("");
      setDelay("");
      reload();
    } catch (ex) {
      setFormErr(errorMessage(ex));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <Panel
        title="Decision log"
        subtitle="Every executed decision is written back to the operational database and later scored against reality."
        actions={
          <>
            <label htmlFor="d-filter" className="sr-only">
              Filter by status
            </label>
            <select
              id="d-filter"
              className={`${inputClass} w-auto py-1.5`}
              value={filter}
              onChange={(e) => setFilter(e.target.value as typeof filter)}
            >
              <option value="all">All statuses</option>
              <option value="pending">Pending</option>
              <option value="evaluated">Evaluated</option>
            </select>
            <Button variant="secondary" onClick={reload} disabled={loading}>
              {loading ? <Spinner label="Refreshing" /> : "↻"} Refresh
            </Button>
          </>
        }
      >
        {error && <ErrorState message={error} onRetry={reload} />}
        {!data && loading && <LoadingState label="Loading decisions…" />}
        {data && data.length === 0 && filter === "all" && (
          <EmptyState title="No decisions yet">Execute a prescription from the Prescriptions tab to start the loop.</EmptyState>
        )}
        {data && (filter !== "all" || data.length > 0) && rows.length === 0 && !loading && <EmptyState title={`No ${filter} decisions`} />}
        {rows.length > 0 && (
          <div className="-mx-4 overflow-x-auto sm:mx-0">
            <table className="w-full min-w-[960px] text-left text-sm">
              <caption className="sr-only">Executed decisions, newest first</caption>
              <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-400">
                <tr>
                  <th scope="col" className="px-3 py-2 font-medium">#</th>
                  <th scope="col" className="px-3 py-2 font-medium">Shipment</th>
                  <th scope="col" className="px-3 py-2 font-medium">Plan</th>
                  <th scope="col" className="px-3 py-2 font-medium">Status</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Est. spend</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Actual spend</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Est. total</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Realised total</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Savings</th>
                  <th scope="col" className="px-3 py-2"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {rows.map((d) => (
                  <tr key={d.decision_id} className={String(d.decision_id) === targetId ? "bg-cyan-400/10" : ""}>
                    <td className="px-3 py-2.5 font-mono text-xs text-slate-300">{d.decision_id}</td>
                    <td className="px-3 py-2.5">
                      <div className="font-mono text-xs text-slate-100">{d.shipment_id}</div>
                      <div className="text-xs text-slate-500">{fmtDate(d.created_at)}</div>
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-1.5 text-slate-100">
                        <span className="rounded bg-slate-800 px-1 font-mono text-[11px] text-slate-300">#{d.option_rank}</span>
                        {d.label}
                      </div>
                      <div className="text-xs text-slate-500">
                        {d.followed_recommendation ? "★ AI recommended" : "Override"}
                        {d.decided_by ? ` · ${d.decided_by}` : ""}
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={d.status} positive={d.positive_outcome} />
                      {d.outcome_source && <div className="mt-1 text-[11px] text-slate-500">{d.outcome_source} outcome</div>}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">{fmtUsd(d.estimated_cost)}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">
                      {fmtUsd(d.actual_cost)}
                      {d.cost_error_pct !== null && (
                        <div className="text-[11px] text-slate-500">
                          {d.cost_error_pct >= 0 ? "+" : ""}
                          {d.cost_error_pct.toFixed(1)}% vs est.
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">
                      {fmtUsd(d.estimated_total_cost)}
                      <div className="text-[11px] text-slate-500">
                        {fmtDays(d.expected_delay_days)} delay
                        {d.days_saved !== null && d.days_saved !== undefined ? ` · ${fmtDays(d.days_saved)} saved` : ""}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">
                      {fmtUsd(d.realized_total_cost)}
                      {d.actual_delay_days !== null && (
                        <div className="text-[11px] text-slate-500">{fmtDays(d.actual_delay_days)} delay</div>
                      )}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right tabular-nums font-medium ${
                        d.savings === null ? "text-slate-500" : d.savings >= 0 ? "text-emerald-300" : "text-red-300"
                      }`}
                    >
                      {d.savings === null ? "—" : `${d.savings >= 0 ? "+" : "−"}${fmtUsd(Math.abs(d.savings))}`}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      {d.status === "pending" ? (
                        <Button variant="ghost" className="px-2 py-1 text-xs" onClick={() => pick(d)}>
                          Enter outcome
                        </Button>
                      ) : (
                        <span className="text-xs text-slate-500" title="Each decision accepts one outcome">
                          {d.outcome_source === "manual" ? "Entered" : "Simulated"}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="Record actual outcome"
        subtitle="Manually enter what the decision really cost. Realised total = actual spend + actual delay × daily penalty."
      >
        <form id="outcome-form" onSubmit={submit} className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Field label="Decision" htmlFor="o-decision" hint={`${pending.length} pending`}>
            <select id="o-decision" className={inputClass} value={targetId} onChange={(e) => setTargetId(e.target.value)}>
              <option value="">Select decision…</option>
              {pending.map((d) => (
                <option key={d.decision_id} value={d.decision_id}>
                  #{d.decision_id} · {d.shipment_id} · {d.label}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Actual spend (USD)" htmlFor="o-cost">
            <input
              id="o-cost"
              type="number"
              min="0"
              step="100"
              inputMode="decimal"
              className={inputClass}
              value={cost}
              onChange={(e) => setCost(e.target.value)}
            />
          </Field>
          <Field label="Actual delay (days)" htmlFor="o-delay">
            <input
              id="o-delay"
              type="number"
              min="0"
              step="0.1"
              inputMode="decimal"
              className={inputClass}
              value={delay}
              onChange={(e) => setDelay(e.target.value)}
            />
          </Field>
          <div className="flex items-end">
            <Button type="submit" className="w-full" disabled={saving || !data?.length}>
              {saving && <Spinner label="Saving" />}
              {saving ? "Saving…" : "Save outcome"}
            </Button>
          </div>
        </form>
        {formErr && (
          <div className="mt-4">
            <ErrorState message={formErr} />
          </div>
        )}
      </Panel>
    </div>
  );
}

function StatusBadge({ status, positive }: { status: DecisionRecord["status"]; positive: boolean | null }) {
  if (status === "pending") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-600 px-2 py-0.5 text-xs text-slate-200">
        <span aria-hidden="true" style={{ color: STATUS.warning }}>◷</span>
        Pending
      </span>
    );
  }
  const good = positive === true;
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-600 px-2 py-0.5 text-xs text-slate-200">
      <span aria-hidden="true" style={{ color: good ? STATUS.good : STATUS.critical }}>
        {good ? "✓" : "✕"}
      </span>
      Evaluated · {good ? "positive" : "negative"}
    </span>
  );
}
