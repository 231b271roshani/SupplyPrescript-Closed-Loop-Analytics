"use client";

import { useState, type FormEvent } from "react";
import {
  api,
  errorMessage,
  type Constraints,
  type DecisionRecord,
  type PrescriptionOption,
  type PrescriptionResponse,
  type Prediction,
} from "@/lib/api";
import { C, CostDelayScatter, CostStackBar, LegendItem } from "./charts";
import {
  Button,
  EmptyState,
  ErrorState,
  Field,
  LoadingState,
  Panel,
  RiskBadge,
  Spinner,
  StatTile,
  fmtDays,
  fmtPct,
  fmtUsd,
  inputClass,
} from "./ui";
import { useApi } from "./useApi";

const DEFAULTS: Constraints = {
  budget: 20000,
  max_delay_days: 7,
  daily_delay_penalty: 2500,
  order_value: 100000,
};

const FIELDS: { key: keyof Constraints; label: string; hint: string; step: string }[] = [
  { key: "budget", label: "Budget (USD)", hint: "Hard cap on action spend", step: "500" },
  { key: "max_delay_days", label: "Max delay (days)", hint: "Acceptable residual delay", step: "0.5" },
  { key: "daily_delay_penalty", label: "Daily delay penalty (USD)", hint: "Cost per residual delay day", step: "100" },
  { key: "order_value", label: "Order value (USD)", hint: "Scales premium sourcing cost", step: "1000" },
];

export function Prescriptions({
  shipmentId,
  onGoQueue,
  onExecuted,
  onError,
}: {
  shipmentId: string | null;
  onGoQueue: () => void;
  onExecuted: (d: DecisionRecord) => void;
  onError: (title: string, body: string) => void;
}) {
  if (!shipmentId) {
    return (
      <Panel title="Prescriptions">
        <EmptyState title="No shipment selected">
          <p>Pick a shipment from the Risk Queue to generate optimised mitigation plans.</p>
          <Button className="mt-3" onClick={onGoQueue}>
            Open Risk Queue
          </Button>
        </EmptyState>
      </Panel>
    );
  }
  return <PrescriptionWorkspace shipmentId={shipmentId} onExecuted={onExecuted} onError={onError} />;
}

function PrescriptionWorkspace({
  shipmentId,
  onExecuted,
  onError,
}: {
  shipmentId: string;
  onExecuted: (d: DecisionRecord) => void;
  onError: (title: string, body: string) => void;
}) {
  const shipment = useApi(() => api.shipment(shipmentId), `shipment-${shipmentId}`);
  const [form, setForm] = useState<Record<keyof Constraints, string>>({
    budget: String(DEFAULTS.budget),
    max_delay_days: String(DEFAULTS.max_delay_days),
    daily_delay_penalty: String(DEFAULTS.daily_delay_penalty),
    order_value: String(DEFAULTS.order_value),
  });
  const [decidedBy, setDecidedBy] = useState("");
  const [result, setResult] = useState<PrescriptionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [executing, setExecuting] = useState<number | null>(null);
  const [executed, setExecuted] = useState<Record<number, number>>({});

  async function prescribe(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const body: Partial<Constraints> = {};
    for (const f of FIELDS) {
      const raw = form[f.key].trim();
      if (raw === "") continue;
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0) {
        setErr(`${f.label} must be a non-negative number.`);
        return;
      }
      body[f.key] = v;
    }
    setBusy(true);
    setErr(null);
    try {
      const r = await api.prescribe(shipmentId, body);
      setResult(r);
      setExecuted({});
    } catch (ex) {
      setErr(errorMessage(ex));
    } finally {
      setBusy(false);
    }
  }

  async function execute(option: PrescriptionOption) {
    if (!result) return;
    setExecuting(option.rank);
    try {
      const d = await api.createDecision(result.prescription_id, option.rank, decidedBy.trim() || undefined);
      setExecuted((prev) => ({ ...prev, [option.rank]: d.decision_id }));
      onExecuted(d);
    } catch (ex) {
      onError("Decision not recorded", errorMessage(ex));
    } finally {
      setExecuting(null);
    }
  }

  const prediction: Prediction | null =
    result?.prediction ??
    (shipment.data && shipment.data.delay_probability !== null
      ? {
          delay_probability: shipment.data.delay_probability,
          is_delayed: !!shipment.data.is_delayed,
          predicted_delay_days: shipment.data.predicted_delay_days ?? 0,
          expected_delay_days: shipment.data.expected_delay_days ?? 0,
          risk_level: shipment.data.risk_level ?? "low",
        }
      : null);

  return (
    <div className="space-y-6">
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            Shipment <span className="font-mono text-cyan-300">{shipmentId}</span>
            {prediction && <RiskBadge level={prediction.risk_level} />}
          </span>
        }
        subtitle={
          shipment.data
            ? `${shipment.data.supplier} · ${shipment.data.product} · ${shipment.data.shipping_method} · promised ${shipment.data.promised_delivery_date}`
            : undefined
        }
      >
        {shipment.error && <ErrorState message={shipment.error} onRetry={shipment.reload} />}
        {!shipment.data && shipment.loading && <LoadingState label="Loading prediction…" />}
        {shipment.data && !prediction && (
          <EmptyState title="No prediction available">The model is not trained yet.</EmptyState>
        )}
        {prediction && (
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <StatTile label="Delay probability" value={fmtPct(prediction.delay_probability)} />
            <StatTile label="Days late if delayed" value={fmtDays(prediction.predicted_delay_days)} />
            <StatTile
              label="Expected delay"
              value={fmtDays(prediction.expected_delay_days)}
              sub="probability × days late"
            />
            <StatTile label="Classification" value={prediction.is_delayed ? "Delayed" : "On time"} sub="p ≥ 50% = delayed" />
          </div>
        )}
      </Panel>

      <Panel title="Business constraints" subtitle="The MILP optimiser never exceeds the budget.">
        <form onSubmit={prescribe} className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {FIELDS.map((f) => (
            <Field key={f.key} label={f.label} hint={f.hint} htmlFor={`c-${f.key}`}>
              <input
                id={`c-${f.key}`}
                type="number"
                min="0"
                step={f.step}
                inputMode="decimal"
                className={inputClass}
                value={form[f.key]}
                onChange={(e) => setForm((p) => ({ ...p, [f.key]: e.target.value }))}
              />
            </Field>
          ))}
          <div className="flex items-end">
            <Button type="submit" className="w-full" disabled={busy}>
              {busy && <Spinner label="Optimising" />}
              {busy ? "Optimising…" : result ? "Re-run optimiser" : "Generate prescriptions"}
            </Button>
          </div>
        </form>
        {err && (
          <div className="mt-4">
            <ErrorState message={err} />
          </div>
        )}
      </Panel>

      {result && <Results result={result} decidedBy={decidedBy} setDecidedBy={setDecidedBy} executing={executing} executed={executed} onExecute={execute} />}
    </div>
  );
}

function Results({
  result,
  decidedBy,
  setDecidedBy,
  executing,
  executed,
  onExecute,
}: {
  result: PrescriptionResponse;
  decidedBy: string;
  setDecidedBy: (v: string) => void;
  executing: number | null;
  executed: Record<number, number>;
  onExecute: (o: PrescriptionOption) => void;
}) {
  const options = result.options.slice(0, 3);
  if (options.length === 0) {
    return (
      <Panel title="Prescriptions">
        <EmptyState title="No feasible plan under these constraints">
          Increase the budget or relax the maximum delay, then re-run. Doing nothing is expected to cost{" "}
          {fmtUsd(result.baseline_cost)}.
        </EmptyState>
      </Panel>
    );
  }
  const scaleMax = Math.max(result.baseline_cost, ...options.map((o) => o.total_cost));
  const fastest = Math.min(...options.map((o) => o.expected_delay_days));
  const lowestSpend = Math.min(...options.map((o) => o.action_cost));

  return (
    <Panel
      title={`Top ${options.length} prescriptions`}
      subtitle={`Prescription #${result.prescription_id} · ranked by total expected cost · do-nothing baseline ${fmtUsd(
        result.baseline_cost,
      )}`}
      actions={
        <div className="flex items-center gap-2">
          <label htmlFor="decided-by" className="text-xs text-slate-400">
            Decided by
          </label>
          <input
            id="decided-by"
            className={`${inputClass} w-40 py-1.5`}
            placeholder="planner name"
            value={decidedBy}
            onChange={(e) => setDecidedBy(e.target.value)}
          />
        </div>
      }
    >
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1fr_22rem]">
        <div>
          <div className="mb-3 flex flex-wrap items-center gap-4">
            <LegendItem color={C.s1} label="Action spend" />
            <LegendItem color={C.s2} label="Expected delay penalty" />
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-400">
              <span aria-hidden="true" className="inline-block h-3 w-0.5 bg-slate-300" />
              Do-nothing baseline
            </span>
          </div>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            {options.map((o) => (
              <OptionCard
                key={o.rank}
                option={o}
                baseline={result.baseline_cost}
                scaleMax={scaleMax}
                isFastest={o.expected_delay_days === fastest}
                isLowestSpend={o.action_cost === lowestSpend}
                executing={executing === o.rank}
                disabled={executing !== null}
                decisionId={executed[o.rank]}
                onExecute={() => onExecute(o)}
              />
            ))}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
          <h3 className="text-sm font-semibold text-slate-100">Cost vs speed</h3>
          <p className="mb-2 text-xs text-slate-400">Total expected cost against residual delay, per option.</p>
          <CostDelayScatter
            maxDelay={result.constraints.max_delay_days}
            points={[
              ...options.map((o) => ({
                id: String(o.rank),
                label: `#${o.rank} ${o.label}`,
                delay: o.expected_delay_days,
                cost: o.total_cost,
              })),
              {
                id: "baseline",
                label: "Do nothing",
                delay: result.prediction.expected_delay_days,
                cost: result.baseline_cost,
                baseline: true,
              },
            ]}
          />
        </div>
      </div>
    </Panel>
  );
}

function OptionCard({
  option: o,
  baseline,
  scaleMax,
  isFastest,
  isLowestSpend,
  executing,
  disabled,
  decisionId,
  onExecute,
}: {
  option: PrescriptionOption;
  baseline: number;
  scaleMax: number;
  isFastest: boolean;
  isLowestSpend: boolean;
  executing: boolean;
  disabled: boolean;
  decisionId?: number;
  onExecute: () => void;
}) {
  const recommended = o.rank === 1;
  const vsBaseline = baseline - o.total_cost;
  return (
    <article
      aria-labelledby={`opt-${o.rank}`}
      className={`flex flex-col rounded-xl border p-4 ${
        recommended ? "border-cyan-400/70 bg-cyan-400/5 shadow-lg shadow-cyan-950" : "border-slate-800 bg-slate-950/50"
      }`}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="rounded-md bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-slate-300">#{o.rank}</span>
        {recommended && (
          <span className="rounded-md bg-cyan-400 px-1.5 py-0.5 text-xs font-semibold text-slate-950">★ Recommended</span>
        )}
        {isFastest && (
          <span className="rounded-md border border-slate-600 px-1.5 py-0.5 text-xs text-slate-200">⚡ Fastest</span>
        )}
        {isLowestSpend && (
          <span className="rounded-md border border-slate-600 px-1.5 py-0.5 text-xs text-slate-200">$ Lowest spend</span>
        )}
      </div>
      <h3 id={`opt-${o.rank}`} className="mt-2 text-sm font-semibold text-slate-50">
        {o.label}
      </h3>

      <div className="mt-3">
        <p className="text-xs text-slate-400">Total expected cost</p>
        <p className="text-2xl font-semibold tabular-nums text-white">{fmtUsd(o.total_cost)}</p>
        <p className={`text-xs font-medium ${vsBaseline >= 0 ? "text-emerald-300" : "text-red-300"}`}>
          {vsBaseline >= 0 ? "▼" : "▲"} {fmtUsd(Math.abs(vsBaseline))} {vsBaseline >= 0 ? "cheaper" : "dearer"} than doing
          nothing
        </p>
      </div>

      <div className="mt-3">
        <CostStackBar actionCost={o.action_cost} penaltyCost={o.delay_penalty_cost} baseline={baseline} scaleMax={scaleMax} />
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
        <Metric label="Action spend" value={fmtUsd(o.action_cost)} />
        <Metric label="Delay penalty" value={fmtUsd(o.delay_penalty_cost)} />
        <Metric label="Residual delay" value={fmtDays(o.expected_delay_days)} />
        <Metric label="Days saved" value={fmtDays(o.days_saved)} />
      </dl>

      <div className="mt-4">
        <p className="mb-1.5 text-xs font-medium text-slate-400">Action mix</p>
        <ul className="space-y-1.5">
          {o.actions.map((a) => (
            <li key={a.key} className="text-xs">
              <div className="flex justify-between gap-2 text-slate-200">
                <span>{a.label}</span>
                <span className="tabular-nums">{fmtPct(a.share)}</span>
              </div>
              <div className="mt-0.5 h-1.5 rounded-full bg-slate-800" aria-hidden="true">
                <div className="h-full rounded-full bg-slate-400" style={{ width: `${Math.min(100, a.share * 100)}%` }} />
              </div>
            </li>
          ))}
        </ul>
      </div>

      <p className="mt-4 flex-1 text-xs leading-relaxed text-slate-400">{o.rationale}</p>

      <div className="mt-4">
        {decisionId !== undefined ? (
          <p
            role="status"
            className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-center text-sm font-medium text-emerald-100"
          >
            ✓ Executed — decision #{decisionId}
          </p>
        ) : (
          <Button
            className="w-full"
            variant={recommended ? "primary" : "secondary"}
            onClick={onExecute}
            disabled={disabled}
            aria-label={`Execute decision: option ${o.rank}, ${o.label}`}
          >
            {executing && <Spinner label="Executing" />}
            {executing ? "Executing…" : "Execute Decision"}
          </Button>
        )}
      </div>
    </article>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-slate-500">{label}</dt>
      <dd className="tabular-nums text-slate-100">{value}</dd>
    </div>
  );
}
