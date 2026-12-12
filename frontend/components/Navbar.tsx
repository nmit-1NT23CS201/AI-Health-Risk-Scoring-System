"use client";

import Link from "next/link";
import { useRef } from "react";
import { motion } from "framer-motion";
import HaleMark from "./HaleMark";
import { BarChart3, ClipboardList, History, ShieldAlert } from "lucide-react";
import { SPRING_SNAPPY } from "@/lib/motion";

export type TabId = "assessment" | "history" | "performance";

const TABS: { id: TabId; label: string; hint: string; icon: typeof ClipboardList }[] = [
  { id: "assessment", label: "Assessment", hint: "New screening", icon: ClipboardList },
  { id: "history", label: "History", hint: "Saved assessments", icon: History },
  { id: "performance", label: "Model performance", hint: "Validation metrics", icon: BarChart3 },
];

/** DOM id of the tab button for a view (referenced by the panel's aria-labelledby). */
export const tabId = (id: TabId) => `tab-${id}`;
/** DOM id of the tab panel for a view (rendered in app/page.tsx). */
export const panelId = (id: TabId) => `panel-${id}`;

/** Clinical top bar: product identity and the research-use notice. */
export function TopBar() {
  return (
    <header className="topbar">
      <Link href="/" className="brand" aria-label="Hale home">
        <HaleMark size={34} className="brand-logo" />
        <div>
          <div className="brand-name">Hale</div>
          <div className="brand-sub">Screening workspace</div>
        </div>
      </Link>
      <div className="topbar-right">
        <span className="research-badge">
          <ShieldAlert size={14} aria-hidden /> Research prototype · not for diagnosis
        </span>
      </div>
    </header>
  );
}

/**
 * Vertical WAI-ARIA tabs (automatic activation): one tab stop with a roving tabindex; arrow keys,
 * Home and End move between views and select them. Only the active panel is rendered, so
 * aria-controls is set on the selected tab only.
 */
export default function Navbar({ tab, onChange }: { tab: TabId; onChange: (t: TabId) => void }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  function onKeyDown(e: React.KeyboardEvent, index: number) {
    const n = TABS.length;
    const keys: Record<string, number> = {
      ArrowDown: (index + 1) % n,
      ArrowRight: (index + 1) % n,
      ArrowUp: (index - 1 + n) % n,
      ArrowLeft: (index - 1 + n) % n,
      Home: 0,
      End: n - 1,
    };
    const next = keys[e.key];
    if (next === undefined) return;
    e.preventDefault();
    refs.current[next]?.focus();
    onChange(TABS[next].id);
  }

  return (
    <nav className="sidebar" aria-label="Main">
      <div className="side-tabs" role="tablist" aria-label="Sections" aria-orientation="vertical">
        {TABS.map(({ id, label, hint, icon: Icon }, i) => {
          const selected = tab === id;
          return (
            <button
              key={id}
              ref={(el) => {
                refs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={tabId(id)}
              aria-label={label}
              aria-selected={selected}
              aria-controls={selected ? panelId(id) : undefined}
              tabIndex={selected ? 0 : -1}
              className="side-tab"
              onClick={() => onChange(id)}
              onKeyDown={(e) => onKeyDown(e, i)}
            >
              {selected && <motion.span layoutId="sidebar-active-bar" className="side-active-bar" transition={SPRING_SNAPPY} aria-hidden />}
              <Icon size={18} aria-hidden />
              <span className="side-text">
                <span className="side-label">{label}</span>
                <span className="side-hint">{hint}</span>
              </span>
            </button>
          );
        })}
      </div>
      <div className="side-foot">
        <p>
          Models trained on NHANES 2021–2023 (US adults). Estimates support screening conversations; they are not a
          diagnosis.
        </p>
      </div>
    </nav>
  );
}
