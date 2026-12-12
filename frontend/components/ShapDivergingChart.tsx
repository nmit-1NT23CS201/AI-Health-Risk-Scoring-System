"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, Info, Lightbulb, TriangleAlert } from "lucide-react";
import type { Explanation, FeatureAttribution, Inputs } from "@/lib/types";
import { displayValue } from "@/lib/labels";
import { CATEGORY_LABEL, KNOWLEDGE_BASE } from "@/lib/knowledgeBase";
import { FLOW } from "@/lib/motion";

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

  function yourValue(f: FeatureAttribution): string {
    if (f.was_imputed) return "not provided";
    const raw = submitted[f.feature];
    const shown = raw !== undefined ? raw : f.input_value;
    if (shown === null || shown === undefined) return "";
    return displayValue(f.feature, shown, units[f.feature]);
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
      <div className="shap-rows" role="list">
        {feats.map((f, i) => {
          const width = (Math.abs(f.shap_value) / maxAbs) * 50;
          const cls =
            f.direction === "raises_model_output" ? "raises" : f.direction === "lowers_model_output" ? "lowers" : "neutral";
          const info = KNOWLEDGE_BASE[f.feature];
          const isOpen = open === f.feature;
          const text = yourValue(f);
          return (
            <div role="listitem" key={f.feature}>
              <button
                type="button"
                className={`shap-row${isOpen ? " open" : ""}`}
                aria-expanded={isOpen}
                onClick={() => setOpen(isOpen ? null : f.feature)}
                title="Click to read what this factor means"
              >
                <div className="shap-name">
                  <div className="n">
                    {f.label}
                    {info?.counterIntuitiveNote && (
                      <span className="flag" title="Can look surprising: tap to read why">
                        <TriangleAlert size={12} />
                      </span>
                    )}
                    <ChevronDown size={12} className="chev" />
                  </div>
                  <div className={`v${f.was_imputed ? " imputed" : ""}`}>
                    {info && <span className={`kb-pill ${info.category}`}>{CATEGORY_LABEL[info.category]}</span>}
                    {text}
                  </div>
                </div>
                <div className="shap-plot">
                  <div className="shap-center" />
                  <motion.div
                    className={`shap-bar ${cls}`}
                    initial={cls === "neutral" ? false : { width: 0 }}
                    animate={cls === "neutral" ? undefined : { width: `${width}%` }}
                    transition={{ type: "spring", stiffness: 90, damping: 16, mass: 0.9, delay: 0.2 + i * 0.05 }}
                  />
                </div>
              </button>

              <AnimatePresence initial={false}>
                {isOpen && info && (
                  <motion.div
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
                        <Info size={13} />
                        In this estimate it {f.direction === "raises_model_output" ? "pushes the result up" : f.direction === "lowers_model_output" ? "pulls the result down" : "has almost no effect"}
                        {f.was_imputed ? " (you did not provide a value, so a typical value was assumed)" : ""}. This is a statistical
                        association, not a cause.
                      </p>
                      {info.counterIntuitiveNote && (
                        <div className="kb-surprise">
                          <TriangleAlert size={14} />
                          <div>
                            <strong>Why this can look surprising</strong>
                            <p>{info.counterIntuitiveNote}</p>
                          </div>
                        </div>
                      )}
                      {info.actionableTip && tipRelevant(f) && (
                        <p className="kb-tip">
                          <Lightbulb size={13} />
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