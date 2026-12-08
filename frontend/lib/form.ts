import type { FeatureMeta, Inputs } from "./types";

export type FormValues = Record<string, string>;

/** Plain decimal numbers, optionally signed / in exponent form. Rejects hex, "Infinity", commas, etc. */
const NUMBER_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

/**
 * Converts raw form strings into an API `inputs` object, driven entirely by the backend
 * feature metadata (no field lists or encodings here). Empty optional fields are omitted;
 * the backend sends them to the model as missing.
 */
export function buildInputs(
  features: FeatureMeta[],
  values: FormValues,
): { inputs: Inputs; errors: Record<string, string> } {
  const inputs: Inputs = {};
  const errors: Record<string, string> = {};

  for (const f of features) {
    const raw = (values[f.name] ?? "").trim();
    if (raw === "") {
      if (f.required) errors[f.name] = "Required";
      continue;
    }
    if (f.allowed_values) {
      if (!f.allowed_values.includes(raw)) errors[f.name] = "Choose one of the options";
      else inputs[f.name] = raw;
      continue;
    }
    // Numeric fields are free-text inputs (type="text" inputMode="decimal"), so anything the user types
    // reaches this check: an unparseable entry such as "1e" or "12,5" is reported, never silently dropped.
    const n = NUMBER_RE.test(raw) ? Number(raw) : NaN;
    if (!Number.isFinite(n)) {
      errors[f.name] = "Enter a number";
      continue;
    }
    const { min, max } = f.hard_bounds;
    if (min !== null && n < min) errors[f.name] = `Must be at least ${min}`;
    else if (max !== null && n > max) errors[f.name] = `Must be at most ${max}`;
    else inputs[f.name] = n;
  }
  return { inputs, errors };
}

function defaultPercentDigits(pct: number): number {
  return pct >= 10 ? 1 : 2;
}

/**
 * Formats a probability (0–1) as a percentage. With no `digits`, uses 1 decimal at or above 10% and
 * 2 below, and shows "<0.1%" for tiny non-zero values.
 */
export function formatPercent(p: number, digits?: number): string {
  const pct = p * 100;
  if (digits === undefined) {
    if (pct > 0 && pct < 0.1) return "<0.1%";
    digits = defaultPercentDigits(pct);
  }
  return `${pct.toFixed(digits)}%`;
}

/**
 * Formats an estimated probability and its screening threshold together, adding decimals until the
 * displayed numbers agree with the decision: a "below threshold" result is never shown with a
 * probability that rounds to the threshold or above it, and an "at or above" result is never shown
 * rounding below it. Use this wherever a probability and its threshold appear side by side.
 */
export function formatProbabilityAndThreshold(
  probability: number,
  threshold: number,
  positive: boolean,
): { probability: string; threshold: string } {
  const p = probability * 100;
  const t = threshold * 100;
  let dp = defaultPercentDigits(p);
  let dt = defaultPercentDigits(t);
  let extended = false;
  for (;;) {
    const rp = Number(p.toFixed(dp));
    const rt = Number(t.toFixed(dt));
    if ((positive ? rp >= rt : rp < rt) || Math.max(dp, dt) >= 6) break;
    dp = dt = Math.max(dp, dt) + 1;
    extended = true;
  }
  // "<0.1%" is only safe when it cannot blur the comparison with the threshold.
  const tinyOk = !extended && p > 0 && p < 0.1 && !positive && t >= 0.1;
  return {
    probability: tinyOk ? "<0.1%" : formatPercent(probability, dp),
    threshold: formatPercent(threshold, dt),
  };
}

export function formatNumber(n: number): string {
  return Number.isInteger(n) ? String(n) : n.toFixed(2).replace(/\.?0+$/, "");
}
