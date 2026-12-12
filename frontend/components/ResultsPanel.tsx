"use client";

import { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, ClipboardList, Info, ShieldAlert, TriangleAlert, Watch } from "lucide-react";
import type { Disease, DiseaseResult, Explanation, Inputs, PredictResponse } from "@/lib/types";
import { formatProbabilityAndThreshold } from "@/lib/form";
import { KNOWLEDGE_BASE } from "@/lib/knowledgeBase";
import { EASE_OUT_EXPO, STAGGER_CONTAINER, STAGGER_ITEM, TAP } from "@/lib/motion";
import ThresholdGauge from "./ThresholdGauge";
import ShapDivergingChart from "./ShapDivergingChart";
import PreventiveGuidanceCard from "./PreventiveGuidanceCard";

function joinNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? "";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** Plain-English summary of the top drivers (top_features are already ordered by influence). */
function explanationSummary(expl: Explanation): string {
  const ups = expl.top_features.filter((f) => f.direction === "raises_model_output").slice(0, 3);
  const down = expl.top_features.find((f) => f.direction === "lowers_model_output");
  const parts: string[] = [];
  if (ups.length > 0) parts.push(`The factors pushing this estimate up the most are ${joinNames(ups.map((f) => f.label))}.`);
  if (down) parts.push(`The biggest factor pulling it down is ${down.label}.`);
  if (parts.length === 0) parts.push("No single factor stands out for this estimate.");
  parts.push("These are statistical patterns in the survey data the model learned from, not causes.");
  const surprising = [...ups, ...(down ? [down] : [])].some((f) => KNOWLEDGE_BASE[f.feature]?.counterIntuitiveNote);
  if (surprising) parts.push("A few of these can look surprising; click a factor below to see why.");
  return parts.join(" ");
}

export const DISEASE_META: Record<Disease, { title: string; short: string; sub: string }> = {
  cvd: { title: "Cardiovascular disease", short: "Cardiovascular", sub: "Heart failure, coronary disease, angina, heart attack, stroke" },
  diabetes: { title: "Diabetes", short: "Diabetes", sub: "Glycaemic status" },
  hypertension: { title: "Hypertension", short: "Hypertension", sub: "High blood pressure" },
};

/** Strip survey / guideline codes such as "(NHANES MCQ160B-F)" or "(JNC7-style, NHANES)" for display. */
function plainDefinition(text: string): string {
  return text.replace(/\s*\([^)]*(NHANES|JNC7)[^)]*\)/g, "").replace(/\s+\./g, ".");
}

function RiskTile({
  result,
  selected,
  index,
  onSelect,
  onKey,
  tileRef,
}: {
  result: DiseaseResult;
  selected: boolean;
  index: number;
  onSelect: () => void;
  onKey: (e: React.KeyboardEvent, i: number) => void;
  tileRef: (el: HTMLButtonElement | null) => void;
}) {
  const positive = result.decision_label === "screen_positive";
  const shown = formatProbabilityAndThreshold(result.probability, result.threshold, positive);
  const meta = DISEASE_META[result.disease];
  return (
    <motion.button
      ref={tileRef}
      type="button"
      role="tab"
      id={`risk-tab-${result.disease}`}
      aria-selected={selected}
      aria-controls={selected ? "risk-detail" : undefined}
      tabIndex={selected ? 0 : -1}
      className={`risk-tile ${positive ? "positive" : "negative"}${selected ? " selected" : ""}`}
      onClick={onSelect}
      onKeyDown={(e) => onKey(e, index)}
      variants={STAGGER_ITEM}
      whileHover={selected ? undefined : { y: -2 }}
      whileTap={TAP}
    >
      <span className="tile-top">
        <span className="tile-name">{meta.short}</span>
        <span className={`status-chip ${positive ? "positive" : "negative"}`}>
          <span className="dot" aria-hidden />
          {positive ? "Above threshold" : "Below threshold"}
        </span>
      </span>
      <span className="tile-prob">{shown.probability}</span>
      <span className="tile-caption">estimated probability · threshold {shown.threshold}</span>
      <ThresholdGauge probability={result.probability} threshold={result.threshold} positive={positive} compact />
    </motion.button>
  );
}

function Detail({
  result,
  submitted,
  labels,
  units,
  watchFields,
}: {
  result: DiseaseResult;
  submitted: Inputs;
  labels: Record<string, string>;
  units: Record<string, string | null>;
  watchFields: Set<string>;
}) {
  const positive = result.decision_label === "screen_positive";
  const meta = DISEASE_META[result.disease];
  const nameOf = (n: string) => labels[n] ?? n;
  const expl = result.explanation;
  const fromWatch = expl?.top_features.filter((f) => watchFields.has(f.feature)).map((f) => f.label) ?? [];

  return (
    <motion.div
      className="risk-detail"
      role="tabpanel"
      id="risk-detail"
      aria-labelledby={`risk-tab-${result.disease}`}
      tabIndex={0}
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -4 }}
      transition={{ duration: 0.16, ease: EASE_OUT_EXPO }}
    >
      <div className="detail-head">
        <div>
          <h3>{meta.title}</h3>
          <p>{meta.sub}</p>
        </div>
        <span className={`decision ${positive ? "positive" : "negative"}`}>
          {positive ? "At or above the screening threshold" : "Below the screening threshold"}
        </span>
      </div>

      <div className="detail-grid">
        <section className="detail-card" aria-labelledby="factors-title">
          <h4 id="factors-title">Key contributing factors</h4>
          {expl ? (
            <>
              <p className="plain-summary">{explanationSummary(expl)}</p>
              <ShapDivergingChart explanation={expl} submitted={submitted} units={units} />
              <p className="fine">
                Bar length shows relative influence within this chart only. It is not a percentage-point change in the
                probability and does not show cause and effect.
                {fromWatch.length > 0 && (
                  <>
                    {" "}
                    <Watch size={12} aria-hidden /> From smartwatch: {fromWatch.join(", ")}.
                  </>
                )}
              </p>
            </>
          ) : (
            <div className="banner banner-info">
              <Info size={16} />
              <span>{result.explanation_unavailable_reason ?? "Contributing factors are not available for this estimate."}</span>
            </div>
          )}
        </section>

        <section className="detail-card" aria-labelledby="about-title">
          <h4 id="about-title">About this estimate</h4>
          <dl className="about-list">
            <div>
              <dt>What it estimates</dt>
              <dd>{plainDefinition(result.target_definition)}</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>
                {result.model_name} · Mode {result.mode}
              </dd>
            </div>
            {result.warnings.length > 0 && (
              <div>
                <dt>
                  <TriangleAlert size={13} aria-hidden /> Warnings
                </dt>
                <dd>
                  <ul>
                    {result.warnings.map((w, i) => (
                      <li key={`${i}-${w}`}>{w}</li>
                    ))}
                  </ul>
                </dd>
              </div>
            )}
            {result.imputed_features.length > 0 && (
              <div>
                <dt>Not provided ({result.imputed_features.length})</dt>
                <dd>
                  {result.imputed_features.map(nameOf).join(', ')}
                  <span className="fine-inline"> (filled with typical values)</span>
                </dd>
              </div>
            )}
            {result.ignored_inputs.length > 0 && (
              <div>
                <dt>Provided but not used here</dt>
                <dd className="tags">
                  {result.ignored_inputs.map((n) => (
                    <span className="tag" key={n}>
                      {nameOf(n)}
                    </span>
                  ))}
                </dd>
                <dd className="fine">These measurements help define the condition itself, so they are left out of its estimate.</dd>
              </div>
            )}
          </dl>
          <p className="fine">{result.probability_note}</p>
        </section>
      </div>
    </motion.div>
  );
}

export function ResultsEmpty({ onImport }: { onImport: () => void }) {
  return (
    <div className="results-empty">
      <div className="tiles placeholder" aria-hidden>
        {(["cvd", "diabetes", "hypertension"] as Disease[]).map((d) => (
          <div className="risk-tile ghost" key={d}>
            <span className="tile-name">{DISEASE_META[d].short}</span>
            <span className="tile-prob">— %</span>
            <span className="ghost-bar" />
          </div>
        ))}
      </div>
      <div className="empty-guide">
        <ClipboardList size={22} aria-hidden />
        <div>
          <h2 id="results-heading" className="empty-title">
            Results will appear here
          </h2>
          <ol>
            <li>Enter age, sex and BMI (required) on the left; add anything else you know.</li>
            <li>Optionally import a week of smartwatch data to fill pulse, activity and sitting time.</li>
            <li>Select <strong>Run assessment</strong> to see three independent estimates side by side.</li>
          </ol>
          <button type="button" className="btn-secondary" onClick={onImport}>
            <Watch size={15} aria-hidden /> Import smartwatch data
          </button>
        </div>
      </div>
    </div>
  );
}

export function ResultsLoading() {
  return (
    <div className="results-loading" aria-busy="true">
      <span className="sr-only">Calculating estimates…</span>
      <div className="tiles">
        {[0, 1, 2].map((i) => (
          <div className="risk-tile skeleton-tile" key={i} />
        ))}
      </div>
      <div className="skeleton-detail" />
    </div>
  );
}

export default function ResultsPanel({
  response,
  submitted,
  labels,
  units,
  watchFields,
  headingRef,
}: {
  response: PredictResponse;
  submitted: Inputs;
  labels: Record<string, string>;
  units: Record<string, string | null>;
  watchFields: Set<string>;
  headingRef: React.Ref<HTMLHeadingElement>;
}) {
  const results = response.results;
  // Open the first condition that screens positive, otherwise the first one.
  const [selected, setSelected] = useState<Disease>(
    () => (results.find((r) => r.decision_label === "screen_positive") ?? results[0]).disease,
  );
  const tileRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const current = results.find((r) => r.disease === selected) ?? results[0];

  function onKey(e: React.KeyboardEvent, i: number) {
    const n = results.length;
    const keys: Record<string, number> = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 };
    const next = keys[e.key];
    if (next === undefined) return;
    e.preventDefault();
    tileRefs.current[next]?.focus();
    setSelected(results[next].disease);
  }

  const positives = results.filter((r) => r.decision_label === "screen_positive").length;

  return (
    <div className="results">
      <div className="results-bar">
        <div>
          <h2 id="results-heading" ref={headingRef} tabIndex={-1}>
            Risk summary
          </h2>
          <p>
            {positives === 0
              ? "All three estimates are below their screening thresholds."
              : `${positives} of ${results.length} estimate${positives === 1 ? " is" : "s are"} at or above the screening threshold.`}
          </p>
        </div>
        <div className="results-meta">
          <span className="mode-badge">Mode {response.mode}</span>
          <span className="mono">{new Date(response.created_at).toLocaleString()}</span>
          {response.history_saved && (
            <span className="saved">
              <CheckCircle2 size={14} aria-hidden /> Saved
            </span>
          )}
        </div>
      </div>

      {(response.warnings.length > 0 || response.input_adjustments.length > 0) && (
        <div className="banner banner-warn compact">
          <TriangleAlert size={15} />
          <div>
            {[...response.warnings, ...response.input_adjustments].map((w, i) => (
              <div key={`${i}-${w}`}>{w}</div>
            ))}
          </div>
        </div>
      )}

      <motion.div
        className="tiles"
        role="tablist"
        aria-label="Conditions"
        variants={STAGGER_CONTAINER}
        initial="hidden"
        animate="show"
      >
        {results.map((r, i) => (
          <RiskTile
            key={r.config_key}
            result={r}
            index={i}
            selected={r.disease === current.disease}
            onSelect={() => setSelected(r.disease)}
            onKey={onKey}
            tileRef={(el) => {
              tileRefs.current[i] = el;
            }}
          />
        ))}
      </motion.div>

      <AnimatePresence mode="wait" initial={false}>
        <Detail
          key={current.config_key}
          result={current}
          submitted={submitted}
          labels={labels}
          units={units}
          watchFields={watchFields}
        />
      </AnimatePresence>

      <PreventiveGuidanceCard results={results} submitted={submitted} labels={labels} units={units} />

      <p className="disclaimer-line">
        <ShieldAlert size={14} aria-hidden /> {response.disclaimer}
      </p>
    </div>
  );
}
