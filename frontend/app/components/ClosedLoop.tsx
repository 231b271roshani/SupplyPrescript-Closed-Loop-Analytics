"use client";

import { useState } from "react";
import { api, errorMessage, type EvaluateResponse, type ModelMetrics } from "@/lib/api";
import { CalibrationBars, EstimatedVsRealisedChart } from "./charts";
import {
  Button,
  EmptyState,
  ErrorState,
  LoadingState,
  Panel,
  Spinner,
  StatTile,
  fmtDate,
  fmtNum,
  fmtPct,
  fmtUsd,
  fmtUsdCompact,
} from "./ui";
import { useApi } from "./useApi";

export function ClosedLoop({
  onNotify,
  onModelChanged,
}: {
  onNotify: (kind: "success" | "error", title: string, body?: string) => void;
  onModelChanged: () => void;
}) {
  const roi = useApi(() => api.roi(), "roi");
  const calibration = useApi(() => api.calibration(), "calibration");
  const model = useApi(() => api.model(), "model");

  const [evaluating, setEvaluating] = useState(false);
  const [evalResult, setEvalResult] = useState<EvaluateResponse | null>(null);
  const [evalErr, setEvalErr] = useState<string | null>(null);
  const [retraining, setRetraining] = useState(false);
  const [retrainErr, setRetrainErr] = useState<string | null>(null);
  const [showTable, setShowTable] = useState(false);

  function refreshAll() {
    roi.reload();
    calibration.reload();
    model.reload();
  }

  async function evaluate() {
    setEvaluating(true);
    setEvalErr(null);
    try {
      const r = await api.evaluate(true);
      setEvalResult(r);
      onNotify(
        "success",
        `Closed-loop evaluation: ${r.evaluated} decision${r.evaluated === 1 ? "" : "s"} scored`,
        r.retrained ? `Model retrained (${r.retrain_reason ?? "trigger met"}).` : "No retraining needed.",
      );
      refreshAll();
      if (r.retrained) onModelChanged();
    } catch (ex) {
      setEvalErr(errorMessage(ex));
    } finally {
      setEvaluating(false);
    }
  }

  async function retrain() {
    setRetraining(true);
    setRetrainErr(null);
    try {
      const m: ModelMetrics = await api.retrain();
      onNotify("success", `Model retrained: ${m.version ?? "new version"}`, `F1 ${fmtNum(m.f1)} · ROC AUC ${fmtNum(m.roc_auc)}`);
      model.reload();
      onModelChanged();
    } catch (ex) {
      setRetrainErr(errorMessage(ex));
    } finally {
      setRetraining(false);
    }
  }

  const r = roi.data;
  const timeline = (r?.timeline ?? []).slice(-24);
  const calRows = Object.entries(calibration.data ?? {}).map(([key, v]) => ({
    key,
    label: v.label,
    multiplier: v.multiplier,
    observations: v.observations,
  }));

  return (
    <div className="space-y-6">
      {/* evaluation control */}
      <Panel
        title="Closed-loop evaluation"
        subtitle="Score pending decisions against actual outcomes, recalibrate action costs, and retrain the model when drift is detected."
        actions={
          <>
            <Button variant="secondary" onClick={refreshAll} disabled={roi.loading}>
              {roi.loading ? <Spinner label="Refreshing" /> : "↻"} Refresh
            </Button>
            <Button onClick={evaluate} disabled={evaluating}>
              {evaluating && <Spinner label="Evaluating" />}
              {evaluating ? "Evaluating…" : "Run closed-loop evaluation"}
            </Button>
          </>
        }
      >
        {evalErr && <ErrorState message={evalErr} />}
        {evalResult ? (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3" aria-live="polite">
            <StatTile label="Decisions evaluated" value={evalResult.evaluated} />
            <StatTile
              label="Model retrained"
              value={evalResult.retrained ? "Yes" : "No"}
              sub={evalResult.retrain_reason ?? (evalResult.retrained ? undefined : "Thresholds not exceeded")}
            />
            <StatTile
              label="New model metrics"
              value={evalResult.metrics ? `F1 ${fmtNum(evalResult.metrics.f1)}` : "—"}
              sub={
                evalResult.metrics
                  ? `MAE ${fmtNum(evalResult.metrics.mae_days, 2)} d · v${evalResult.metrics.version ?? "?"}`
                  : "unchanged"
              }
            />
          </div>
        ) : (
          !evalErr && (
            <p className="text-sm text-slate-400">
              Evaluation is forced for all pending decisions. Outcomes come from the backend&apos;s outcome simulator.
            </p>
          )
        )}
      </Panel>

      {/* KPIs */}
      <Panel title="Decision ROI">
        {roi.error && <ErrorState message={roi.error} onRetry={roi.reload} />}
        {!r && roi.loading && <LoadingState label="Loading ROI analytics…" />}
        {r && (
          <>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
              <StatTile
                label="Positive outcome rate"
                value={r.evaluated ? fmtPct(r.positive_rate) : "—"}
                sub={`${r.positive_outcomes} of ${r.evaluated} evaluated`}
              />
              <StatTile label="Total savings" value={fmtUsdCompact(r.total_savings)} sub="vs do-nothing baseline" />
              <StatTile label="Average ROI" value={r.evaluated ? fmtPct(r.avg_roi, 1) : "—"} sub="savings ÷ realised cost" />
              <StatTile
                label="Recommendation follow rate"
                value={r.total_decisions ? fmtPct(r.recommendation_follow_rate) : "—"}
                sub={`${r.total_decisions} decisions · ${r.pending} pending`}
              />
              <StatTile label="AI-recommended positive" value={r.evaluated ? fmtPct(r.ai_recommended_positive_rate) : "—"} sub="rank #1 executed" />
              <StatTile label="Override positive" value={r.evaluated ? fmtPct(r.override_positive_rate) : "—"} sub="rank #2–3 executed" />
            </div>

            <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Estimated vs realised total cost per decision</h3>
                  <p className="text-xs text-slate-400">Last {timeline.length} decisions. Gaps reveal cost-model bias the loop corrects.</p>
                </div>
                {timeline.length > 0 && (
                  <Button variant="ghost" className="text-xs" onClick={() => setShowTable((v) => !v)} aria-expanded={showTable}>
                    {showTable ? "Show chart" : "Show table"}
                  </Button>
                )}
              </div>
              {timeline.length === 0 ? (
                <EmptyState title="No decisions yet">Execute prescriptions and evaluate them to populate this chart.</EmptyState>
              ) : showTable ? (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[520px] text-left text-sm">
                    <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
                      <tr>
                        <th scope="col" className="px-3 py-2 font-medium">Decision</th>
                        <th scope="col" className="px-3 py-2 font-medium">Created</th>
                        <th scope="col" className="px-3 py-2 text-right font-medium">Estimated</th>
                        <th scope="col" className="px-3 py-2 text-right font-medium">Realised</th>
                        <th scope="col" className="px-3 py-2 text-right font-medium">Savings</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {timeline.map((t) => (
                        <tr key={t.decision_id}>
                          <td className="px-3 py-2 font-mono text-xs text-slate-300">#{t.decision_id}</td>
                          <td className="px-3 py-2 text-xs text-slate-400">{fmtDate(t.created_at)}</td>
                          <td className="px-3 py-2 text-right tabular-nums text-slate-200">{fmtUsd(t.estimated_total_cost)}</td>
                          <td className="px-3 py-2 text-right tabular-nums text-slate-200">{fmtUsd(t.realized_total_cost)}</td>
                          <td className="px-3 py-2 text-right tabular-nums text-slate-200">{fmtUsd(t.savings)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <EstimatedVsRealisedChart
                  rows={timeline.map((t) => ({
                    id: t.decision_id,
                    estimated: t.estimated_total_cost,
                    realised: t.realized_total_cost,
                  }))}
                />
              )}
            </div>
          </>
        )}
      </Panel>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <Panel
          title="Action cost calibration"
          subtitle="Learned multiplier on each action's estimated cost (EMA of actual ÷ estimated). Fed back into the optimiser."
        >
          {calibration.error && <ErrorState message={calibration.error} onRetry={calibration.reload} />}
          {!calibration.data && calibration.loading && <LoadingState label="Loading calibration…" />}
          {calibration.data && calRows.length === 0 && <EmptyState title="No calibration data yet" />}
          {calRows.length > 0 && <CalibrationBars rows={calRows} />}
          {r && r.by_action.length > 0 && (
            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[420px] text-left text-xs">
                <caption className="mb-1 text-left text-slate-400">Per-action decision accuracy</caption>
                <thead className="border-b border-slate-800 uppercase text-slate-500">
                  <tr>
                    <th scope="col" className="px-2 py-1.5 font-medium">Action</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-medium">Decisions</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-medium">Avg cost error</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-medium">Multiplier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-slate-200">
                  {r.by_action.map((a) => (
                    <tr key={a.key}>
                      <td className="px-2 py-1.5">{a.label}</td>
                      <td className="px-2 py-1.5 text-right tabular-nums">{a.decisions}</td>
                      <td className="px-2 py-1.5 text-right tabular-nums">
                        {a.avg_cost_error_pct === null ? "—" : `${a.avg_cost_error_pct >= 0 ? "+" : ""}${a.avg_cost_error_pct.toFixed(1)}%`}
                      </td>
                      <td className="px-2 py-1.5 text-right tabular-nums">{a.multiplier.toFixed(2)}x</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <Panel
          title="Prediction model"
          subtitle="XGBoost delay classifier + regressor, retrained from closed-loop feedback."
          actions={
            <Button variant="secondary" onClick={retrain} disabled={retraining}>
              {retraining && <Spinner label="Retraining" />}
              {retraining ? "Retraining…" : "Retrain now"}
            </Button>
          }
        >
          {retrainErr && (
            <div className="mb-4">
              <ErrorState message={retrainErr} />
            </div>
          )}
          {model.error && <ErrorState message={model.error} onRetry={model.reload} />}
          {!model.data && model.loading && <LoadingState label="Loading model info…" />}
          {model.data && (
            <>
              {!model.data.version && (
                <EmptyState title="No trained model">Click “Retrain now” or run python -m ml.train_model.</EmptyState>
              )}
              {model.data.version && (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  <StatTile label="Current version" value={<span className="text-lg">{model.data.version}</span>} sub={fmtDate(model.data.metrics?.trained_at)} />
                  <StatTile label="Accuracy" value={fmtNum(model.data.metrics?.accuracy)} />
                  <StatTile label="F1" value={fmtNum(model.data.metrics?.f1)} />
                  <StatTile label="ROC AUC" value={fmtNum(model.data.metrics?.roc_auc)} />
                  <StatTile label="MAE (days)" value={fmtNum(model.data.metrics?.mae_days, 2)} sub="delayed test rows" />
                  <StatTile
                    label="Training rows"
                    value={model.data.metrics?.rows ?? "—"}
                    sub={`${model.data.metrics?.feedback_rows ?? 0} feedback rows`}
                  />
                </div>
              )}
              <h3 className="mt-5 mb-2 text-sm font-semibold text-slate-100">Retraining history</h3>
              {model.data.runs.length === 0 ? (
                <EmptyState title="No training runs recorded" />
              ) : (
                <div className="max-h-72 overflow-auto">
                  <table className="w-full min-w-[520px] text-left text-xs">
                    <thead className="sticky top-0 border-b border-slate-800 bg-slate-900 uppercase text-slate-500">
                      <tr>
                        <th scope="col" className="px-2 py-1.5 font-medium">Version</th>
                        <th scope="col" className="px-2 py-1.5 font-medium">Trained</th>
                        <th scope="col" className="px-2 py-1.5 font-medium">Trigger</th>
                        <th scope="col" className="px-2 py-1.5 text-right font-medium">F1</th>
                        <th scope="col" className="px-2 py-1.5 text-right font-medium">AUC</th>
                        <th scope="col" className="px-2 py-1.5 text-right font-medium">MAE d</th>
                        <th scope="col" className="px-2 py-1.5 text-right font-medium">Rows (+fb)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 text-slate-200">
                      {model.data.runs.map((run) => (
                        <tr key={`${run.version}-${run.trained_at}`} className={run.version === model.data?.version ? "bg-cyan-400/5" : ""}>
                          <td className="px-2 py-1.5 font-mono">
                            {run.version}
                            {run.version === model.data?.version && <span className="ml-1 text-cyan-300">(current)</span>}
                          </td>
                          <td className="px-2 py-1.5 text-slate-400">{fmtDate(run.trained_at)}</td>
                          <td className="px-2 py-1.5">{run.trigger}</td>
                          <td className="px-2 py-1.5 text-right tabular-nums">{fmtNum(run.f1)}</td>
                          <td className="px-2 py-1.5 text-right tabular-nums">{fmtNum(run.roc_auc)}</td>
                          <td className="px-2 py-1.5 text-right tabular-nums">{fmtNum(run.mae_days, 2)}</td>
                          <td className="px-2 py-1.5 text-right tabular-nums">
                            {run.rows ?? "—"} (+{run.feedback_rows ?? 0})
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </Panel>
      </div>
    </div>
  );
}
