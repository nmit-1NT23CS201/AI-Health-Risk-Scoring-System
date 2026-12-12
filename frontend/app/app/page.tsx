"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { AlertCircle, Watch, X } from "lucide-react";
import Navbar, { TopBar, panelId, tabId, type TabId } from "@/components/Navbar";
import AssessmentForm, { type SampleProfile } from "@/components/AssessmentForm";
import ResultsPanel, { ResultsEmpty, ResultsLoading } from "@/components/ResultsPanel";
import WearableImport from "@/components/WearableImport";
import HistoryView from "@/components/HistoryView";
import ModelPerformanceView from "@/components/ModelPerformanceView";
import { ApiError, getFeatures, predict } from "@/lib/api";
import { buildInputs, type FormValues } from "@/lib/form";
import { EASE_OUT_EXPO } from "@/lib/motion";
import type { FeatureMeta, Inputs, Mode, PredictResponse, WearableSummary } from "@/lib/types";

/* Quick-fill demo profiles (sample data only; option strings are the backend's allowed values). */
const PROFILES: Record<Mode, SampleProfile[]> = {
  A: [
    {
      id: "a-lower",
      label: "Lower-risk profile",
      values: {
        age: "34", gender: "female", bmi: "22.4", waist_circumference: "74",
        mean_sbp: "108", mean_dbp: "68", mean_pulse: "66",
        smoking_status: "never", alcohol_frequency: "current", physical_activity_level: "high",
        sedentary_minutes: "240", education_level: "5", poverty_income_ratio: "4.1",
      },
    },
    {
      id: "a-higher",
      label: "Higher-risk profile",
      values: {
        age: "61", gender: "male", bmi: "33.1", waist_circumference: "113",
        mean_sbp: "146", mean_dbp: "92", mean_pulse: "82",
        smoking_status: "former", alcohol_frequency: "current", physical_activity_level: "low",
        sedentary_minutes: "540", education_level: "3", poverty_income_ratio: "1.6",
      },
    },
  ],
  B: [
    {
      id: "b-lower",
      label: "Lower-risk profile",
      values: {
        age: "38", gender: "female", bmi: "23.1", waist_circumference: "76",
        mean_sbp: "110", mean_dbp: "70", mean_pulse: "68",
        smoking_status: "never", alcohol_frequency: "current", physical_activity_level: "high",
        sedentary_minutes: "260", education_level: "5", poverty_income_ratio: "3.9",
        hba1c: "5.2", fasting_glucose: "88", total_cholesterol: "176", hdl_cholesterol: "63",
        triglycerides: "84", ldl_cholesterol: "98", serum_creatinine: "0.7", blood_urea_nitrogen: "12",
        serum_uric_acid: "4.2", alt_enzyme: "16", ast_enzyme: "18", hemoglobin: "13.4",
        wbc_count: "6.1", platelet_count: "240", rdw: "12.9", serum_albumin: "4.4",
      },
    },
    {
      id: "b-higher",
      label: "Higher-risk profile",
      values: {
        age: "63", gender: "male", bmi: "32.6", waist_circumference: "112",
        mean_sbp: "144", mean_dbp: "90", mean_pulse: "80",
        smoking_status: "former", alcohol_frequency: "current", physical_activity_level: "low",
        sedentary_minutes: "520", education_level: "3", poverty_income_ratio: "1.8",
        hba1c: "6.4", fasting_glucose: "122", total_cholesterol: "228", hdl_cholesterol: "38",
        triglycerides: "212", ldl_cholesterol: "148", serum_creatinine: "1.1", blood_urea_nitrogen: "19",
        serum_uric_acid: "7.0", alt_enzyme: "34", ast_enzyme: "29", hemoglobin: "14.6",
        wbc_count: "7.8", platelet_count: "262", rdw: "13.9", serum_albumin: "4.0",
      },
    },
  ],
};

export default function Home() {
  const [tab, setTab] = useState<TabId>("assessment");
  const [mode, setMode] = useState<Mode>("A");
  const [featuresByMode, setFeaturesByMode] = useState<Partial<Record<Mode, FeatureMeta[]>>>({});
  // Loading / error are tracked per mode so a slow response for one mode never clears or
  // overwrites the state of the other one after a quick switch.
  const [featuresLoadingByMode, setFeaturesLoadingByMode] = useState<Partial<Record<Mode, boolean>>>({});
  const [featuresErrorByMode, setFeaturesErrorByMode] = useState<Partial<Record<Mode, string | null>>>({});
  const featuresInFlight = useRef<Set<Mode>>(new Set());
  const [values, setValues] = useState<FormValues>({});
  const [saveToHistory, setSaveToHistory] = useState(true);
  const [patientName, setPatientName] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [serverErrors, setServerErrors] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ response: PredictResponse; submitted: Inputs } | null>(null);
  const [liveMessage, setLiveMessage] = useState("");
  const [wearableOpen, setWearableOpen] = useState(false);
  // Fields whose current value came from the smartwatch import; editing a field removes its badge.
  const [watchFields, setWatchFields] = useState<Set<string>>(() => new Set());
  const [toast, setToast] = useState<string | null>(null);
  const resultsRef = useRef<HTMLElement>(null);
  const resultsHeadingRef = useRef<HTMLHeadingElement>(null);
  // Incremented on every submit, mode switch and reset; a predict response is applied only if it
  // still belongs to the latest generation.
  const predictGeneration = useRef(0);

  const loadFeatures = useCallback(async (m: Mode) => {
    if (featuresInFlight.current.has(m)) return; // one request per mode at a time
    featuresInFlight.current.add(m);
    setFeaturesLoadingByMode((prev) => ({ ...prev, [m]: true }));
    setFeaturesErrorByMode((prev) => ({ ...prev, [m]: null }));
    try {
      const data = await getFeatures(m);
      setFeaturesByMode((prev) => ({ ...prev, [m]: data.fields }));
    } catch (e) {
      setFeaturesErrorByMode((prev) => ({ ...prev, [m]: e instanceof Error ? e.message : "Could not load the form." }));
    } finally {
      featuresInFlight.current.delete(m);
      setFeaturesLoadingByMode((prev) => ({ ...prev, [m]: false }));
    }
  }, []);

  const featuresMissing = !featuresByMode[mode];
  const featuresFailed = !!featuresErrorByMode[mode];
  useEffect(() => {
    // Auto-load once per mode; after a failure, wait for the user's explicit "Try again".
    if (featuresMissing && !featuresFailed) void loadFeatures(mode);
  }, [mode, featuresMissing, featuresFailed, loadFeatures]);

  const features = featuresByMode[mode] ?? null;
  const featuresLoading = !!featuresLoadingByMode[mode];
  const featuresError = featuresErrorByMode[mode] ?? null;

  const { labels, units } = useMemo(() => {
    const l: Record<string, string> = {};
    const u: Record<string, string | null> = {};
    for (const list of Object.values(featuresByMode)) {
      for (const f of list ?? []) {
        l[f.name] = f.label;
        u[f.name] = f.unit;
      }
    }
    return { labels: l, units: u };
  }, [featuresByMode]);

  /** Drops any displayed result / error and invalidates an in-flight prediction. */
  function discardResults() {
    predictGeneration.current += 1;
    setSubmitting(false);
    setResult(null);
    setError(null);
    setServerErrors([]);
    setLiveMessage("");
  }

  async function handleSubmit(formValues: FormValues) {
    if (!features || submitting) return;
    const { inputs } = buildInputs(features, formValues);
    const generation = ++predictGeneration.current;
    const submittedMode = mode;
    setSubmitting(true);
    setError(null);
    setServerErrors([]);
    setLiveMessage("Calculating estimates…");
    try {
      const name = patientName.trim();
      const response = await predict({
        mode: submittedMode,
        inputs,
        include_explanation: true,
        save_to_history: saveToHistory,
        patient_name: saveToHistory && name ? name : undefined,
      });
      if (generation !== predictGeneration.current) return; // mode switched / form reset meanwhile
      setResult({ response, submitted: inputs });
      setLiveMessage(
        `Assessment complete: ${response.results.length} estimates shown${response.history_saved ? ", saved to history" : ""}.`,
      );
      requestAnimationFrame(() => {
        // On narrow screens the results sit below the form; on desktop they are already in view.
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        resultsHeadingRef.current?.focus({ preventScroll: true });
      });
    } catch (e) {
      if (generation !== predictGeneration.current) return;
      setResult(null);
      if (e instanceof ApiError && e.status === 422 && e.details.length > 0) {
        setServerErrors(e.details);
        setLiveMessage("Some values were not accepted. Please review the form.");
      } else {
        const message = e instanceof ApiError ? e.message : "Something went wrong.";
        setError(message);
        setLiveMessage("");
      }
    } finally {
      if (generation === predictGeneration.current) setSubmitting(false);
    }
  }

  function applyWearable(applied: Record<string, string>, summary: WearableSummary) {
    const names = Object.keys(applied);
    setValues((prev) => ({ ...prev, ...applied }));
    setWatchFields((prev) => new Set([...prev, ...names]));
    setServerErrors([]);
    setWearableOpen(false);
    const days = summary.quality.period_days;
    const msg = `Applied ${names.length} value${names.length === 1 ? "" : "s"} from ${days} day${days === 1 ? "" : "s"} of smartwatch data. Review them before running the assessment.`;
    setToast(msg);
    setLiveMessage(msg);
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <TopBar />
        <Navbar tab={tab} onChange={setTab} />
        <main className="main">
          <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
            {liveMessage}
          </div>
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={tab}
              id={panelId(tab)}
              role="tabpanel"
              aria-labelledby={tabId(tab)}
              className={tab === "assessment" ? "view view-fixed" : "view view-scroll"}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.18, ease: EASE_OUT_EXPO }}
            >
              {tab === "assessment" && (
                <div className="workspace">
                  <AssessmentForm
                    mode={mode}
                    modeLocked={submitting}
                    onModeChange={(m) => {
                      if (submitting || m === mode) return;
                      setMode(m);
                      // Results and errors belong to the previous mode's inputs.
                      discardResults();
                    }}
                    features={features}
                    featuresError={featuresError}
                    featuresLoading={featuresLoading}
                    onRetry={() => void loadFeatures(mode)}
                    values={values}
                    onValueChange={(name, v) => {
                      setValues((prev) => ({ ...prev, [name]: v }));
                      if (watchFields.has(name)) {
                        setWatchFields((prev) => {
                          const next = new Set(prev);
                          next.delete(name);
                          return next;
                        });
                      }
                    }}
                    onFill={(p) => {
                      setValues(p.values);
                      setWatchFields(new Set());
                      setServerErrors([]);
                    }}
                    onReset={() => {
                      setValues({});
                      setPatientName("");
                      setWatchFields(new Set());
                      setToast(null);
                      discardResults();
                    }}
                    profiles={PROFILES[mode]}
                    saveToHistory={saveToHistory}
                    onSaveToHistoryChange={setSaveToHistory}
                    patientName={patientName}
                    onPatientNameChange={setPatientName}
                    submitting={submitting}
                    onSubmit={handleSubmit}
                    serverErrors={serverErrors}
                    watchFields={watchFields}
                    onImportWearable={() => setWearableOpen(true)}
                  />

                  <section
                    ref={resultsRef}
                    className="results-col"
                    aria-labelledby="results-heading"
                    aria-busy={submitting}
                  >
                    {toast && (
                      <div className="toast" role="status">
                        <Watch size={15} aria-hidden />
                        <span>{toast}</span>
                        <button type="button" className="icon-btn" aria-label="Dismiss" onClick={() => setToast(null)}>
                          <X size={14} />
                        </button>
                      </div>
                    )}
                    {submitting ? (
                      <>
                        <h2 id="results-heading" className="sr-only">
                          Results
                        </h2>
                        <ResultsLoading />
                      </>
                    ) : error ? (
                      <>
                        <h2 id="results-heading" className="sr-only">
                          Results
                        </h2>
                        <div className="banner banner-error" role="alert">
                          <AlertCircle size={16} />
                          <div>
                            <strong>{error}</strong>
                          </div>
                        </div>
                      </>
                    ) : result ? (
                      <ResultsPanel
                        key={result.response.submission_id}
                        response={result.response}
                        submitted={result.submitted}
                        labels={labels}
                        units={units}
                        watchFields={watchFields}
                        headingRef={resultsHeadingRef}
                      />
                    ) : (
                      <ResultsEmpty onImport={() => setWearableOpen(true)} />
                    )}
                  </section>
                </div>
              )}

              {tab === "history" && <HistoryView />}
              {tab === "performance" && <ModelPerformanceView />}
            </motion.div>
          </AnimatePresence>
        </main>
        <WearableImport open={wearableOpen} onClose={() => setWearableOpen(false)} onApply={applyWearable} />
      </div>
    </MotionConfig>
  );
}
