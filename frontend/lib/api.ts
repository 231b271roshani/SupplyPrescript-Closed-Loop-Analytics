// Typed client for the SupplyPrescript FastAPI backend (contract: docs/API.md).

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

export type RiskLevel = "low" | "medium" | "high";

export type ActionKey =
  | "air_freight"
  | "secondary_supplier"
  | "split_shipment"
  | "expedite_customs"
  | "delay_launch";

export interface Health {
  status: string;
  model_loaded: boolean;
  model_version: string | null;
  shipments?: number;
  pending_decisions?: number;
}

export interface ShipmentFilters {
  supplier?: string;
  shipping_method?: string;
  risk_level?: RiskLevel;
}

export type DecisionStatus = "pending" | "evaluated";

export interface ActionInfo {
  key: ActionKey | string;
  label: string;
  description: string;
  fixed_cost: number;
  order_value_rate: number;
  delay_reduction: number;
  flat_days_saved: number;
  capacity: number;
  cost_multiplier: number;
}

export interface Shipment {
  shipment_id: string;
  supplier: string;
  product: string;
  order_date: string;
  promised_delivery_date: string;
  actual_delivery_date?: string | null;
  shipping_method: string;
  shipping_cost: number;
  weather_disruption: number;
  port_congestion: number;
  supplier_disruption: number;
  delay_probability: number | null;
  predicted_delay_days: number | null;
  risk_level: RiskLevel | null;
  is_delayed?: boolean | null;
  expected_delay_days?: number | null;
  [key: string]: unknown;
}

export interface Prediction {
  delay_probability: number;
  is_delayed: boolean;
  predicted_delay_days: number;
  expected_delay_days: number;
  risk_level: RiskLevel;
}

export interface Constraints {
  budget: number;
  max_delay_days: number;
  daily_delay_penalty: number;
  order_value: number;
}

export interface OptionAction {
  key: ActionKey | string;
  label: string;
  share: number;
}

export interface PrescriptionOption {
  rank: number;
  label: string;
  actions: OptionAction[];
  action_cost: number;
  expected_delay_days: number;
  days_saved: number;
  delay_penalty_cost: number;
  total_cost: number;
  within_budget: boolean;
  rationale: string;
}

export interface PrescriptionResponse {
  prescription_id: number;
  shipment_id: string;
  prediction: Prediction;
  constraints: Constraints;
  baseline_cost: number;
  options: PrescriptionOption[];
}

export interface DecisionRecord {
  decision_id: number;
  prescription_id: number;
  shipment_id: string;
  option_rank: number;
  label: string;
  actions: OptionAction[];
  estimated_cost: number;
  expected_delay_days: number;
  estimated_total_cost: number;
  baseline_cost: number;
  followed_recommendation: boolean;
  decided_by: string | null;
  status: DecisionStatus;
  created_at: string;
  actual_cost: number | null;
  actual_delay_days: number | null;
  realized_total_cost: number | null;
  cost_error_pct: number | null;
  savings: number | null;
  positive_outcome: boolean | null;
  evaluated_at: string | null;
  days_saved?: number | null;
  daily_delay_penalty?: number | null;
  outcome_source?: "simulated" | "manual" | null;
}

export interface ModelMetrics {
  model?: string;
  regressor?: string;
  version?: string;
  trigger?: string;
  trained_at?: string;
  random_state?: number;
  rows?: number;
  train_rows?: number;
  test_rows?: number;
  feedback_rows?: number;
  delayed_shipments?: number;
  delay_rate?: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  roc_auc?: number;
  mae_days?: number;
  [key: string]: unknown;
}

export interface EvaluateResponse {
  evaluated: number;
  calibration: Record<string, number>;
  retrained: boolean;
  retrain_reason: string | null;
  metrics: ModelMetrics | null;
}

export interface RoiByAction {
  key: string;
  label: string;
  decisions: number;
  avg_cost_error_pct: number | null;
  multiplier: number;
}

export interface RoiTimelinePoint {
  decision_id: number;
  created_at: string;
  estimated_total_cost: number;
  realized_total_cost: number | null;
  savings: number | null;
}

export interface RoiAnalytics {
  total_decisions: number;
  evaluated: number;
  pending: number;
  positive_outcomes: number;
  positive_rate: number | null;
  total_savings: number;
  avg_roi: number | null;
  recommendation_follow_rate: number | null;
  ai_recommended_positive_rate: number | null;
  override_positive_rate: number | null;
  by_action: RoiByAction[];
  timeline: RoiTimelinePoint[];
}

export type Calibration = Record<
  string,
  { label: string; multiplier: number; observations: number }
>;

export interface ModelRun {
  version: string;
  trained_at: string;
  trigger: string;
  accuracy: number | null;
  f1: number | null;
  roc_auc: number | null;
  mae_days: number | null;
  rows: number | null;
  feedback_rows: number | null;
}

export interface ModelInfo {
  version: string | null;
  metrics: ModelMetrics | null;
  runs: ModelRun[];
}

export class ApiError extends Error {
  status: number;
  modelNotTrained: boolean;
  constructor(message: string, status: number, modelNotTrained = false) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.modelNotTrained = modelNotTrained;
  }
}

function detailToText(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc, msg, type}]
    return detail
      .map((d) => {
        if (d && typeof d === "object" && "msg" in d) {
          const loc = Array.isArray((d as { loc?: unknown[] }).loc)
            ? (d as { loc: unknown[] }).loc.filter((p) => p !== "body").join(".")
            : "";
          return loc ? `${loc}: ${(d as { msg: string }).msg}` : (d as { msg: string }).msg;
        }
        return String(d);
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  return "";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      `Cannot reach the API at ${API_BASE_URL}. Start the backend with "uvicorn backend.main:app --port 8001".`,
      0,
    );
  }

  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = detailToText(body?.detail ?? body);
    } catch {
      /* non-JSON error body */
    }
    if (response.status === 503) {
      throw new ApiError(
        `Model not trained yet. Run "python -m ml.train_model" from the repo root, then retry.${
          detail ? ` (${detail})` : ""
        }`,
        503,
        true,
      );
    }
    if (response.status === 404) {
      throw new ApiError(detail || "Not found.", 404);
    }
    if (response.status === 409) {
      throw new ApiError(`Conflict: ${detail || "this resource was already updated."}`, 409);
    }
    if (response.status === 422) {
      throw new ApiError(`Invalid input: ${detail || "check the form values."}`, 422);
    }
    throw new ApiError(
      `Request failed (${response.status} ${response.statusText})${detail ? `: ${detail}` : ""}`,
      response.status,
    );
  }

  return (await response.json()) as T;
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  health: () => request<Health>("/api/health"),
  shipments: (limit = 50, offset = 0, filters: ShipmentFilters = {}) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    for (const [k, v] of Object.entries(filters)) if (v) params.set(k, v);
    return request<Shipment[]>(`/api/shipments?${params.toString()}`);
  },
  shipment: (id: string) => request<Shipment>(`/api/shipments/${encodeURIComponent(id)}`),
  prescribe: (id: string, constraints: Partial<Constraints>) =>
    post<PrescriptionResponse>(`/api/shipments/${encodeURIComponent(id)}/prescriptions`, constraints),
  createDecision: (prescriptionId: number, optionRank: number, decidedBy?: string) =>
    post<DecisionRecord>("/api/decisions", {
      prescription_id: prescriptionId,
      option_rank: optionRank,
      ...(decidedBy ? { decided_by: decidedBy } : {}),
    }),
  decisions: (status?: DecisionStatus) =>
    request<DecisionRecord[]>(status ? `/api/decisions?status=${status}` : "/api/decisions"),
  decision: (id: number) => request<DecisionRecord>(`/api/decisions/${id}`),
  actions: () => request<ActionInfo[]>("/api/actions"),
  recordOutcome: (decisionId: number, actualCost: number, actualDelayDays: number) =>
    post<DecisionRecord>(`/api/decisions/${decisionId}/outcome`, {
      actual_cost: actualCost,
      actual_delay_days: actualDelayDays,
    }),
  evaluate: (force = true) => post<EvaluateResponse>("/api/closed-loop/evaluate", { force }),
  roi: () => request<RoiAnalytics>("/api/analytics/roi"),
  calibration: () => request<Calibration>("/api/calibration"),
  model: () => request<ModelInfo>("/api/model"),
  retrain: () => post<ModelMetrics>("/api/model/retrain"),
};

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}
