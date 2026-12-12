import { getClientId } from "./clientId";
import type {
  FeaturesResponse,
  HistoryDeleteResponse,
  HistoryDetail,
  HistoryList,
  LabParseResponse,
  Mode,
  ModelMetricsResponse,
  ModelVisualsResponse,
  PredictRequest,
  PredictResponse,
  WearableSummary,
} from "./types";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE;

// Localhost is a convenient development default but is almost certainly wrong in a deployed build.
// NEXT_PUBLIC_* values are inlined at build time, so this check reflects how the bundle was built.
if (process.env.NODE_ENV === "production" && !process.env.NEXT_PUBLIC_API_BASE_URL) {
  console.warn(
    `[api] NEXT_PUBLIC_API_BASE_URL was not set when this production build was made; falling back to ${DEFAULT_API_BASE}. ` +
      "Set it to the deployed backend origin and rebuild.",
  );
}

/** Default per-request timeout; prediction (model inference + SHAP) gets longer. */
const DEFAULT_TIMEOUT_MS = 30_000;
const PREDICT_TIMEOUT_MS = 60_000;

export class ApiError extends Error {
  status: number;
  /** Backend error code (e.g. "v2_unavailable"), when the body carried one. */
  code: string | null;
  /** Per-field validation messages (422 only). Backend `details` arrays are never surfaced. */
  details: string[];

  constructor(status: number, message: string, details: string[] = [], code: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

type ValidationItem = { loc?: (string | number)[]; msg?: string };

function describeValidation(items: ValidationItem[]): string[] {
  return items.map((item) => {
    // loc looks like ["body", "A", "inputs", "age"]; keep what follows "inputs".
    const loc = item.loc ?? [];
    const at = loc.indexOf("inputs");
    const field = at >= 0 ? loc.slice(at + 1).join(".") : loc.filter((p) => p !== "body").join(".");
    return field ? `${field}: ${item.msg ?? "invalid value"}` : item.msg ?? "invalid value";
  });
}

function retryAfterText(header: string | null): string {
  if (!header) return "Please wait a moment and try again.";
  const secs = Number(header);
  if (Number.isFinite(secs) && secs >= 0) {
    const n = Math.max(1, Math.ceil(secs));
    return `Please try again in ${n} second${n === 1 ? "" : "s"}.`;
  }
  const when = Date.parse(header);
  if (!Number.isNaN(when)) {
    const n = Math.max(1, Math.ceil((when - Date.now()) / 1000));
    return `Please try again in ${n} second${n === 1 ? "" : "s"}.`;
  }
  return "Please wait a moment and try again.";
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
  let response: Response;
  try {
    const headers = new Headers(init?.headers);
    const clientId = getClientId();
    if (clientId) headers.set("X-Client-ID", clientId);
    response = await fetch(`${API_BASE}${path}`, { ...init, headers, signal: AbortSignal.timeout(timeoutMs) });
  } catch (e) {
    if (e instanceof DOMException && (e.name === "TimeoutError" || e.name === "AbortError")) {
      throw new ApiError(
        0,
        `The assessment service did not respond within ${Math.round(timeoutMs / 1000)} seconds. Please try again.`,
        [],
        "timeout",
      );
    }
    throw new ApiError(0, "Cannot reach the assessment service. Check that the backend is running.", [], "network");
  }
  if (response.ok) {
    return (await response.json()) as T;
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    /* non-JSON error body */
  }
  const obj = (body ?? {}) as Record<string, unknown>;
  const code = typeof obj.error === "string" ? obj.error : null;

  if (response.status === 422 && Array.isArray(obj.detail)) {
    throw new ApiError(422, "Some values were not accepted.", describeValidation(obj.detail as ValidationItem[]), code);
  }
  if (response.status === 413) {
    throw new ApiError(413, "The request was too large for the service to accept.", [], code);
  }
  if (response.status === 429) {
    throw new ApiError(
      429,
      `Too many requests. ${retryAfterText(response.headers.get("Retry-After"))}`,
      [],
      code,
    );
  }
  if (response.status === 503) {
    const message =
      code === "v2_history_unavailable"
        ? "Saved history is temporarily unavailable. Please try again later."
        : code === "v2_unavailable"
          ? "The assessment models are currently unavailable."
          : "The service is temporarily unavailable. Please try again later.";
    throw new ApiError(503, message, [], code);
  }
  if (typeof obj.detail === "string") {
    throw new ApiError(response.status, obj.detail, [], code);
  }
  if (typeof obj.message === "string" && response.status < 500) {
    throw new ApiError(response.status, obj.message, [], code);
  }
  const requestId = typeof obj.request_id === "string" ? ` (reference ${obj.request_id})` : "";
  throw new ApiError(response.status, `The service could not complete the request${requestId}.`, [], code);
}

/**
 * Fire-and-forget request that wakes a sleeping backend (e.g. a Render free instance, which takes
 * about a minute to start) while the visitor is still on the landing page. Errors are ignored.
 */
export function warmUpApi(): void {
  fetch(`${API_BASE}/health`, { method: "GET", cache: "no-store", signal: AbortSignal.timeout(90_000) }).catch(
    () => undefined,
  );
}

export function getFeatures(mode: Mode): Promise<FeaturesResponse> {
  return request<FeaturesResponse>(`/v2/features/${mode}`);
}

export function predict(body: PredictRequest): Promise<PredictResponse> {
  return request<PredictResponse>(
    "/v2/predict",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    PREDICT_TIMEOUT_MS,
  );
}

export function getHistory(limit = 10, beforeId?: number | null): Promise<HistoryList> {
  const q = new URLSearchParams({ limit: String(limit) });
  if (beforeId != null) q.set("before_id", String(beforeId));
  return request<HistoryList>(`/v2/history?${q.toString()}`);
}

export function getHistoryDetail(submissionId: string): Promise<HistoryDetail> {
  return request<HistoryDetail>(`/v2/history/${encodeURIComponent(submissionId)}`);
}

export function deleteHistoryItem(submissionId: string): Promise<HistoryDeleteResponse> {
  return request<HistoryDeleteResponse>(`/v2/history/${encodeURIComponent(submissionId)}`, { method: "DELETE" });
}

export function clearHistory(): Promise<HistoryDeleteResponse> {
  return request<HistoryDeleteResponse>("/v2/history?confirm=true", { method: "DELETE" });
}

export function getModelMetrics(): Promise<ModelMetricsResponse> {
  return request<ModelMetricsResponse>("/v2/model-metrics");
}

/** Precomputed chart data for the Model performance page (offline test-split aggregates only). */
export function getModelVisuals(): Promise<ModelVisualsResponse> {
  return request<ModelVisualsResponse>("/v2/model-visuals");
}

/** Summarises a smartwatch CSV export on the server (nothing is stored) and suggests model inputs. */
export function summarizeWearable(csvText: string): Promise<WearableSummary> {
  return request<WearableSummary>(
    "/v2/wearable/summary",
    { method: "POST", headers: { "Content-Type": "text/csv" }, body: csvText },
    PREDICT_TIMEOUT_MS,
  );
}

/** Sends a digital lab-report PDF as the raw request body (never multipart) so the server parses it in memory only. */
export function parseLabReport(file: File): Promise<LabParseResponse> {
  return request<LabParseResponse>(
    "/v2/parse-lab-report",
    {
      method: "POST",
      headers: { "Content-Type": file.type || "application/pdf" },
      body: file,
    },
    PREDICT_TIMEOUT_MS,
  );
}
