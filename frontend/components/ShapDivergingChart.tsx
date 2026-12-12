"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, Info, Lightbulb, TriangleAlert } from "lucide-react";
import type { Explanation, FeatureAttribution, Inputs } from "@/lib/types";
import { displayValue } from "@/lib/labels";
import { CATEGORY_LABEL, KNOWLEDGE_BASE } from "@/lib/knowledgeBase";
import { EASE_OUT_EXPO, FLOW } from "@/lib/motion";

/**
 * Diverging bar chart centred at 0. Right = raises model output, left = lowers it.
 * Bar length is relative magnitude within this chart only; it is NOT a probability change,
 * so no percentage or numeric probability is ever shown here. Click a factor for its plain-English
 * meaning and, where the statistical direction can look surprising, an honest explanation.
 */
export default function ShapDivergingChart({
  explanation,
  submitted,
  units,
}: {
  explanation: Explanation;
  submitted: Inputs;
  units: Record<string, string | null>;
}) {
  const [open, setOpen] = useState<string | null>(null);
  const feats = explanation.top_features;
  const maxAbs = Math.max(...feats.map((f) => Math.abs(f.shap_value)), 1e-12);

  /** Show a tip only when the user's own value is in a range worth acting on (never for e.g. low cholesterol). */
  function tipRelevant(f: FeatureAttribution): boolean {
    const info = KNOWLEDGE_BASE[f.feature];
    if (!info?.actionableTip) return false;
    if (!info.concerning) return !f.was_imputed;
    const raw = submitted[f.feature];
    return raw !== undefined && info.concerning(raw, submitted);
  }

  function valueText(name: string, imputed: boolean, inputValue: number | null): string {
    if (imputed) return "not provided";
    const raw = submitted[name];
    const shown = raw !== undefined ? raw : inputValue;
    if (shown === null || shown === undefined) return "";
    return displayValue(name, shown, units[name]);
  }

  return (
    <div>
      <div className="shap-axis" aria-hidden>
        <span />
        <div className="shap-axis-labels">
          <span className="l">← lowers model output</span>
          <span className="r">raises model output →</span>
        </div>
      </div>
      <div className="shap-rows" role="list" aria-label="Contributing factors">
        {feats.map((f, i) => {
          const width = (Math.abs(f.shap_value) / maxAbs) * 50;
          const cls =
            f.direction === "raises_model_output" ? "raises" : f.direction === "lowers_model_output" ? "lowers" : "neutral";
          const info = KNOWLEDGE_BASE[f.feature];
          const isOpen = open === f.feature;
          const text = valueText(f.feature, f.was_imputed, f.input_value);
          const directionText =
            cls === "raises" ? "raises model output" : cls === "lowers" ? "lowers model output" : "no clear effect on model output";
          const detailId = `shap-detail-${f.feature}`;

          return (
            <div role="listitem" key={f.feature}>
              <button
                type="button"
                className={`shap-row${isOpen ? " open" : ""}`}
                aria-expanded={isOpen}
                aria-controls={info ? detailId : undefined}
                onClick={() => setOpen(isOpen ? null : f.feature)}
                title="Click to read what this factor means"
              >
                <div className="shap-name">
                  <div className="n">
                    <span>{f.label}</span>
                    {info?.counterIntuitiveNote && (
                      <span className="flag" title="Can look surprising: click to read why">
                        <TriangleAlert size={12} aria-hidden />
                      </span>
                    )}
                    <ChevronDown size={12} className="chev" aria-hidden />
                  </div>
                  <div className={`v${f.was_imputed ? " imputed" : ""}`}>
                    {info && <span className={`kb-pill ${info.category}`}>{CATEGORY_LABEL[info.category]}</span>}
                    {text}
                  </div>
                  <span className="sr-only">
                    {`: ${directionText}${Math.abs(f.shap_value) === maxAbs ? " (strongest influence in this chart)" : ""}`}
                  </span>
                </div>
                <div className="shap-plot" aria-hidden="true">
                  <div className="shap-center" />
                  <motion.div
                    className={`shap-bar ${cls}`}
                    style={{
                      width: cls === "neutral" ? undefined : `${width}%`,
                      transformOrigin: cls === "raises" ? "left center" : "right center",
                    }}
                    initial={cls === "neutral" ? false : { scaleX: 0 }}
                    animate={cls === "neutral" ? undefined : { scaleX: 1 }}
                    transition={{ duration: 0.28, ease: EASE_OUT_EXPO, delay: 0.04 + i * 0.025 }}
                  />
                </div>
              </button>

              <AnimatePresence initial={false}>
                {isOpen && info && (
                  <motion.div
                    id={detailId}
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={FLOW}
                    style={{ overflow: "hidden" }}
                  >
                    <div className="shap-detail">
                      <p>{info.plainSummary}</p>
                      <p className="kb-line">
                        <strong>Healthy reference:</strong> {info.normalContext}
                      </p>
                      <p className="kb-line">
                        <Info size={13} aria-hidden />
                        <span>
                          In this estimate it{" "}
                          {f.direction === "raises_model_output"
                            ? "pushes the result up"
                            : f.direction === "lowers_model_output"
                              ? "pulls the result down"
                              : "has almost no effect"}
                          {f.was_imputed ? " (you did not provide a value, so a typical value was assumed)" : ""}. This is a
                          statistical association, not a cause.
                        </span>
                      </p>
                      {info.counterIntuitiveNote && (
                        <div className="kb-surprise">
                          <TriangleAlert size={14} aria-hidden />
                          <div>
                            <strong>Why this can look surprising</strong>
                            <p>{info.counterIntuitiveNote}</p>
                          </div>
                        </div>
                      )}
                      {info.actionableTip && tipRelevant(f) && (
                        <p className="kb-tip">
                          <Lightbulb size={13} aria-hidden />
                          <span>
                            <strong>Preventive tip:</strong> {info.actionableTip}
                          </span>
                        </p>
                      )}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          );
        })}
      </div>
    </div>
  );
}
