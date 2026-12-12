"use client";

import { useRef } from "react";
import { motion } from "framer-motion";
import type { Mode } from "@/lib/types";
import { SPRING_SNAPPY, TAP } from "@/lib/motion";

const OPTIONS: { id: Mode; title: string; sub: string }[] = [
  { id: "A", title: "Basic", sub: "Profile, vitals, lifestyle" },
  { id: "B", title: "Extended + Labs", sub: "Adds blood biomarkers" },
];

export default function ModeToggle({
  mode,
  onChange,
  disabled = false,
}: {
  mode: Mode;
  onChange: (m: Mode) => void;
  /** Blocks switching (e.g. while a prediction for the current mode is running). */
  disabled?: boolean;
}) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  function onKeyDown(e: React.KeyboardEvent, index: number) {
    const keys: Record<string, number> = {
      ArrowRight: (index + 1) % OPTIONS.length,
      ArrowDown: (index + 1) % OPTIONS.length,
      ArrowLeft: (index - 1 + OPTIONS.length) % OPTIONS.length,
      ArrowUp: (index - 1 + OPTIONS.length) % OPTIONS.length,
      Home: 0,
      End: OPTIONS.length - 1,
    };
    const next = keys[e.key];
    if (next === undefined) return;
    e.preventDefault();
    refs.current[next]?.focus();
    onChange(OPTIONS[next].id);
  }

  return (
    <div className="segmented" role="radiogroup" aria-label="Assessment mode" aria-disabled={disabled || undefined}>
      {OPTIONS.map((o, i) => (
        <motion.button
          key={o.id}
          ref={(el) => {
            refs.current[i] = el;
          }}
          whileTap={disabled ? undefined : TAP}
          type="button"
          role="radio"
          aria-checked={mode === o.id}
          tabIndex={mode === o.id ? 0 : -1}
          disabled={disabled}
          className="segment"
          onClick={() => onChange(o.id)}
          onKeyDown={(e) => onKeyDown(e, i)}
        >
          {mode === o.id && <motion.span layoutId="mode-pill" className="segment-pill" transition={SPRING_SNAPPY} />}
          <span className="segment-body">
            <span className="segment-title">
              Mode {o.id} · {o.title}
            </span>
            <span className="segment-sub">{o.sub}</span>
          </span>
        </motion.button>
      ))}
    </div>
  );
}
