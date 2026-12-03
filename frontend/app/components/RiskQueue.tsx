"use client";

import { useMemo, useState } from "react";
import { api, type RiskLevel, type Shipment } from "@/lib/api";
import { ProbabilityBar } from "./charts";
import {
  Button,
  EmptyState,
  ErrorState,
  LoadingState,
  Panel,
  RISK_META,
  RiskBadge,
  Spinner,
  StatTile,
  fmtDays,
  inputClass,
} from "./ui";
import { useApi } from "./useApi";

type RiskFilter = "all" | RiskLevel;
type SortKey = "prob_desc" | "prob_asc" | "id";

const CSV_HEADERS = [
  "shipment_id",
  "supplier",
  "product",
  "shipping_method",
  "promised_delivery_date",
  "delay_probability",
  "predicted_delay_days",
  "risk_level",
];

function csvField(value: unknown): string {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadCsv(rows: Shipment[]) {
  const lines = [CSV_HEADERS.join(",")];
  for (const s of rows) {
    lines.push(
      [
        s.shipment_id,
        s.supplier,
        s.product,
        s.shipping_method,
        s.promised_delivery_date,
        s.delay_probability,
        s.predicted_delay_days,
        s.risk_level,
      ]
        .map(csvField)
        .join(","),
    );
  }
  const blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `risk-queue-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function RiskQueue({
  selectedId,
  onSelect,
  onPrescribe,
}: {
  selectedId: string | null;
  onSelect: (s: Shipment) => void;
  onPrescribe: (s: Shipment) => void;
}) {
  const [limit, setLimit] = useState(100);
  const [risk, setRisk] = useState<RiskFilter>("all");
  const [sort, setSort] = useState<SortKey>("prob_desc");
  const [query, setQuery] = useState("");
  const { data, error, loading, reload } = useApi(() => api.shipments(limit, 0), `shipments-${limit}`);

  const counts = useMemo(() => {
    const c = { high: 0, medium: 0, low: 0, none: 0 };
    for (const s of data ?? []) {
      if (s.risk_level) c[s.risk_level] += 1;
      else c.none += 1;
    }
    return c;
  }, [data]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = (data ?? []).filter(
      (s) =>
        (risk === "all" || s.risk_level === risk) &&
        (!q || `${s.shipment_id} ${s.supplier} ${s.product}`.toLowerCase().includes(q)),
    );
    const prob = (s: Shipment) => s.delay_probability ?? -1;
    return [...filtered].sort((a, b) =>
      sort === "id"
        ? a.shipment_id.localeCompare(b.shipment_id)
        : sort === "prob_desc"
          ? prob(b) - prob(a)
          : prob(a) - prob(b),
    );
  }, [data, risk, sort, query]);

  const noModel = (data?.length ?? 0) > 0 && counts.none === data!.length;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Shipments loaded" value={data ? data.length : "—"} sub={`first ${limit} by shipment id`} />
        {(["high", "medium", "low"] as const).map((lvl) => (
          <StatTile
            key={lvl}
            label={`${RISK_META[lvl].label} risk`}
            value={
              <span className="inline-flex items-center gap-2">
                <span aria-hidden="true" className="text-base" style={{ color: RISK_META[lvl].color }}>
                  {RISK_META[lvl].icon}
                </span>
                {data ? counts[lvl] : "—"}
              </span>
            }
            sub={data && data.length ? `${((counts[lvl] / data.length) * 100).toFixed(0)}% of queue` : undefined}
          />
        ))}
      </div>

      <Panel
        title="Shipment risk queue"
        subtitle="Predicted delay risk for open shipments. Select one to generate prescriptions."
        actions={
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => downloadCsv(rows)} disabled={rows.length === 0}>
              ⇩ Export CSV
            </Button>
            <Button variant="secondary" onClick={reload} disabled={loading}>
              {loading ? <Spinner label="Refreshing" /> : "↻"} Refresh
            </Button>
          </div>
        }
      >
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="flex flex-col gap-1">
            <label htmlFor="q-search" className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Search
            </label>
            <input
              id="q-search"
              className={inputClass}
              placeholder="ID, supplier, product"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="q-risk" className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Risk level
            </label>
            <select id="q-risk" className={inputClass} value={risk} onChange={(e) => setRisk(e.target.value as RiskFilter)}>
              <option value="all">All levels</option>
              <option value="high">High</option>
              <option value="medium">Medium</option>
              <option value="low">Low</option>
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="q-sort" className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Sort
            </label>
            <select id="q-sort" className={inputClass} value={sort} onChange={(e) => setSort(e.target.value as SortKey)}>
              <option value="prob_desc">Probability: high → low</option>
              <option value="prob_asc">Probability: low → high</option>
              <option value="id">Shipment ID</option>
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="q-limit" className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Load
            </label>
            <select id="q-limit" className={inputClass} value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
              {[50, 100, 200, 500].map((n) => (
                <option key={n} value={n}>
                  {n} shipments
                </option>
              ))}
            </select>
          </div>
        </div>

        {error && <ErrorState message={error} onRetry={reload} />}
        {noModel && (
          <p className="mb-3 rounded-lg border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-100">
            No predictions available — the model is not trained yet.
          </p>
        )}
        {!data && loading && <LoadingState label="Loading shipments…" />}
        {data && data.length === 0 && <EmptyState title="No shipments found">The operational database is empty.</EmptyState>}
        {data && data.length > 0 && rows.length === 0 && (
          <EmptyState title="No shipments match the filters">Try another risk level or clear the search.</EmptyState>
        )}

        {rows.length > 0 && (
          <div className="-mx-4 overflow-x-auto sm:mx-0">
            <table className="w-full min-w-[820px] text-left text-sm">
              <caption className="sr-only">
                Shipments with predicted delay probability, sorted {sort === "id" ? "by id" : "by probability"}
              </caption>
              <thead className="border-b border-slate-800 text-xs uppercase tracking-wide text-slate-400">
                <tr>
                  <th scope="col" className="px-3 py-2 font-medium">Shipment</th>
                  <th scope="col" className="px-3 py-2 font-medium">Supplier / product</th>
                  <th scope="col" className="px-3 py-2 font-medium">Method</th>
                  <th scope="col" className="px-3 py-2 font-medium">Promised</th>
                  <th scope="col" className="px-3 py-2 font-medium">Disruptions</th>
                  <th scope="col" className="px-3 py-2 font-medium">Delay probability</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">Days late if delayed</th>
                  <th scope="col" className="px-3 py-2 font-medium">Risk</th>
                  <th scope="col" className="px-3 py-2"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {rows.map((s) => {
                  const selected = s.shipment_id === selectedId;
                  return (
                    <tr
                      key={s.shipment_id}
                      onClick={() => onSelect(s)}
                      aria-selected={selected}
                      className={`cursor-pointer transition ${selected ? "bg-cyan-400/10" : "hover:bg-slate-800/50"}`}
                    >
                      <td className="px-3 py-2.5 font-mono text-xs text-slate-100">
                        <button
                          type="button"
                          className="rounded text-left hover:text-cyan-300 focus-visible:outline-2 focus-visible:outline-cyan-400"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelect(s);
                          }}
                          aria-pressed={selected}
                        >
                          {selected && <span aria-hidden="true" className="mr-1 text-cyan-400">▸</span>}
                          {s.shipment_id}
                        </button>
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="text-slate-100">{s.supplier}</div>
                        <div className="text-xs text-slate-500">{s.product}</div>
                      </td>
                      <td className="px-3 py-2.5 text-slate-300">{s.shipping_method}</td>
                      <td className="px-3 py-2.5 text-xs text-slate-400">{s.promised_delivery_date}</td>
                      <td className="px-3 py-2.5">
                        <Disruptions s={s} />
                      </td>
                      <td className="px-3 py-2.5">
                        <ProbabilityBar value={s.delay_probability} level={s.risk_level} />
                      </td>
                      <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">{fmtDays(s.predicted_delay_days)}</td>
                      <td className="px-3 py-2.5">
                        <RiskBadge level={s.risk_level} />
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        <Button
                          variant={selected ? "primary" : "secondary"}
                          className="px-2.5 py-1 text-xs"
                          onClick={(e) => {
                            e.stopPropagation();
                            onPrescribe(s);
                          }}
                          disabled={s.delay_probability === null}
                        >
                          Prescribe →
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-3 px-4 text-xs text-slate-500 sm:px-0">
              Showing {rows.length} of {data?.length ?? 0} loaded shipments.
            </p>
          </div>
        )}
      </Panel>
    </div>
  );
}

function Disruptions({ s }: { s: Shipment }) {
  const flags = [
    { on: !!s.weather_disruption, label: "Weather" },
    { on: !!s.port_congestion, label: "Port" },
    { on: !!s.supplier_disruption, label: "Supplier" },
  ].filter((f) => f.on);
  if (!flags.length) return <span className="text-xs text-slate-500">none</span>;
  return (
    <div className="flex flex-wrap gap-1">
      {flags.map((f) => (
        <span key={f.label} className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-300">
          {f.label}
        </span>
      ))}
    </div>
  );
}
