"use client";

import { motion } from "framer-motion";
import { HeartHandshake, Lightbulb, Stethoscope } from "lucide-react";
import type { Disease, DiseaseResult, Inputs } from "@/lib/types";
import { displayValue } from "@/lib/labels";
import { GENERAL_TIPS, KNOWLEDGE_BASE } from "@/lib/knowledgeBase";
import { SPRING } from "@/lib/motion";

const DISEASE_NAME: Record<Disease, string> = {
  cvd: "Cardiovascular",
  diabetes: "Diabetes",
  hypertension: "Hypertension",
};

interface Tip {
  id: string;
  title: string;
  value?: string;
  tip: string;
  linked: string[];
  general?: boolean;
}

/**
 * Collects the user's own modifiable upward drivers across the three conditions (deduplicated and
 * ranked by relative impact) and pairs them with practical, non-diagnostic tips. Tips only appear for
 * values that are actually in a range worth acting on, so a statistical quirk (such as low total
 * cholesterol raising an estimate) never produces advice to move a number in the wrong direction.
 */
export function buildTips(results: DiseaseResult[], submitted: Inputs, units: Record<string, string | null>): Tip[] {
  const acc = new Map<string, { score: number; diseases: Set<Disease> }>();
  for (const r of results) {
    const feats = r.explanation?.top_features ?? [];
    const maxAbs = Math.max(...feats.map((f) => Math.abs(f.shap_value)), 1e-12);
    for (const f of feats) {
      if (f.direction !== "raises_model_output" || f.was_imputed) continue;
      const entry = acc.get(f.feature) ?? { score: 0, diseases: new Set<Disease>() };
      entry.score += Math.abs(f.shap_value) / maxAbs;
      entry.diseases.add(r.disease);
      acc.set(f.feature, entry);
    }
  }
  const tips: Tip[] = [];
  for (const [name, { score, diseases }] of [...acc.entries()].sort((a, b) => b[1].score - a[1].score)) {
    const info = KNOWLEDGE_BASE[name];
    const raw = submitted[name];
    if (!info || info.category === "background" || !info.actionableTip || !info.concerning || raw === undefined) continue;
    if (!info.concerning(raw, submitted)) continue;
    tips.push({
      id: name,
      title: displayName(name),
      value: displayValue(name, raw, units[name]),
      tip: info.actionableTip,
      linked: [...diseases].map((d) => DISEASE_NAME[d]),
    });
    void score;
    if (tips.length === 5) break;
  }
  for (const g of GENERAL_TIPS) {
    if (tips.length >= 3) break;
    tips.push({ id: g.id, title: g.title, tip: g.tip, linked: [], general: true });
  }
  return tips;
}

function displayName(name: string): string {
  const base = name.replace(/_/g, " ");
  return base.charAt(0).toUpperCase() + base.slice(1);
}

export default function PreventiveGuidanceCard({
  results,
  submitted,
  labels,
  units,
}: {
  results: DiseaseResult[];
  submitted: Inputs;
  labels: Record<string, string>;
  units: Record<string, string | null>;
}) {
  const tips = buildTips(results, submitted, units).map((t) => ({ ...t, title: labels[t.id] ?? t.title }));
  const flagged = results.filter((r) => r.decision_label === "screen_positive");

  return (
    <motion.section
      className="glass guidance"
      aria-label="What you can focus on"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING}
    >
      <div className="callout-head">
        <HeartHandshake size={18} />
        <h2>What you can focus on</h2>
      </div>
      <p className="guidance-intro">
        Based on the factors that raised your estimates the most and that you can influence. These are general
        preventive ideas, not medical advice.
      </p>

      <ul className="tip-list">
        {tips.map((t) => (
          <li key={t.id} className="tip">
            <span className="tip-icon" aria-hidden>
              <Lightbulb size={15} />
            </span>
            <div>
              <div className="tip-title">
                {t.title}
                {t.value && <span className="tip-value">your value: {t.value}</span>}
                {t.general && <span className="tip-value">general</span>}
              </div>
              <p>{t.tip}</p>
              {t.linked.length > 0 && <div className="tip-linked">Linked to: {t.linked.join(", ")}</div>}
            </div>
          </li>
        ))}
      </ul>

      {flagged.length > 0 && (
        <div className="banner banner-warn guidance-pro" role="note">
          <Stethoscope size={16} />
          <div>
            <strong>Please share these results with a healthcare professional.</strong>
            <div>
              {flagged.map((r) => DISEASE_NAME[r.disease]).join(", ")}{" "}
              {flagged.length === 1 ? "is" : "are"} at or above the screening threshold. This is not a diagnosis; a
              qualified clinician can check whether anything needs further evaluation.
            </div>
          </div>
        </div>
      )}
    </motion.section>
  );
}