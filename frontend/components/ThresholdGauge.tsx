"use client";

import { motion } from "framer-motion";
import { formatProbabilityAndThreshold } from "@/lib/form";
import { EASE_OUT_EXPO } from "@/lib/motion";

/**
 * Probability track with a pin at the locked screening threshold. The scale adapts so low
 * probabilities stay readable; both end labels state the visible range.
 */
export default function ThresholdGauge({
  probability,
  threshold,
  positive,
  compact = false,
}: {
  probability: number;
  threshold: number;
  positive: boolean;
  /** Slim variant for summary tiles: no pin label or scale (the tile states both in text). */
  compact?: boolean;
}) {
  const needed = Math.max(probability, threshold) * 1.6;
  const scaleMax = Math.min(1, Math.max(0.25, Math.ceil(needed * 20) / 20));
  const fillPct = Math.min(100, (probability / scaleMax) * 100);
  const pinPct = Math.min(100, (threshold / scaleMax) * 100);
  const shown = formatProbabilityAndThreshold(probability, threshold, positive);

  return (
    <div
      className={`gauge${compact ? " compact" : ""}`}
      role="img"
      aria-label={`Estimated probability ${shown.probability}, ${positive ? "at or above" : "below"} the screening threshold of ${shown.threshold}`}
    >
      <div className="gauge-track">
        <div className="gauge-zone" style={{ width: `${100 - pinPct}%` }} />
        <motion.div
          className={`gauge-fill ${positive ? "positive" : "negative"}`}
          initial={{ width: 0 }}
          animate={{ width: `${fillPct}%` }}
          transition={{ duration: 0.34, ease: EASE_OUT_EXPO, delay: 0.08 }}
        />
        <motion.div
          className="gauge-pin"
          style={{ left: `${pinPct}%` }}
          initial={{ opacity: 0, scale: 0.85 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.22, ease: EASE_OUT_EXPO, delay: 0.14 }}
        >
          {!compact && <span className="gauge-pin-label">threshold {shown.threshold}</span>}
          <span className="gauge-pin-dot" />
        </motion.div>
      </div>
      {!compact && (
        <div className="gauge-scale">
          <span>0%</span>
          <span>{Math.round(scaleMax * 100)}%</span>
        </div>
      )}
    </div>
  );
}
