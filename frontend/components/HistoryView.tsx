"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, ChevronDown, History as HistoryIcon, Loader2, RotateCcw, Trash2 } from "lucide-react";
import {
  ApiError,
  clearHistory,
  deleteHistoryItem,
  getFeatures,
  getHistory,
  getHistoryDetail,
} from "@/lib/api";
import { formatPercent, formatProbabilityAndThreshold } from "@/lib/form";
import { EASE_OUT_EXPO, FLOW, SPRING_GENTLE } from "@/lib/motion";
import { displayValue } from "@/lib/labels";
import type { Disease, FeatureMeta, HistoryDetail, HistorySubmission, Mode } from "@/lib/types";

const PAGE_SIZE = 10;

const DISEASE_NAME: Record<Disease, string> = {
  cvd: "Cardiovascular",
  diabetes: "Diabetes",
  hypertension: "Hypertension",
};

// Field metadata (labels, units) per mode, fetched once and shared across rows.
const metaCache = new Map<Mode, Promise<FeatureMeta[]>>();
function loadMeta(mode: Mode): Promise<FeatureMeta[]> {
  let p = metaCache.get(mode);
  if (!p) {
    p = getFeatures(mode)
      .then((r) => r.fields)
      .catch((e) => {
        metaCache.delete(mode);
        throw e;
      });
    metaCache.set(mode, p);
  }
  return p;
}

function formatWhen(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function messageOf(e: unknown): string {
  return e instanceof ApiError || e instanceof Error ? e.message : "Something went wrong.";
}

function DiseasePill({ disease, probability, positive }: { disease: Disease; probability: number; positive: boolean }) {
  return (
    <span className={`hist-pill ${positive ? "positive" : "negative"}`}>
      <span className="dot" aria-hidden />
      <span className="d">{DISEASE_NAME[disease]}</span>
      <span className="p num">{formatPercent(probability)}</span>
      <span className="sr-only">{positive ? "at or above screening threshold" : "below screening threshold"}</span>
    </span>
  );
}

function DetailPanel({ detail, meta }: { detail: HistoryDetail; meta: FeatureMeta[] | null }) {
  const byName = new Map((meta ?? []).map((f) => [f.name, f]));
  const entries = Object.entries(detail.inputs);
  return (
    <div className="hist-detail">
      <div className="note-block">
        <h4>Patient</h4>
        <p className="hist-detail-name">
          {detail.patient_name || "Unnamed assessment"}
          <span className="hist-when"> · {formatWhen(detail.created_at)}</span>
        </p>
      </div>

      <div className="note-block">
        <h4>Submitted inputs</h4>
        <dl className="inputs-grid">
          {entries.map(([name, value]) => {
            const f = byName.get(name);
            return (
              <div key={name} className="kv">
                <dt>{f?.label ?? name.replace(/_/g, " ")}</dt>
                <dd className="num">{displayValue(name, value, f?.unit)}</dd>
              </div>
            );
          })}
        </dl>
      </div>

      <div className="note-block">
        <h4>Decisions at the locked screening thresholds</h4>
        <div className="hist-results">
          {detail.results.map((r) => {
            const shown = formatProbabilityAndThreshold(r.probability, r.threshold, r.predicted_positive);
            return (
            <div key={r.config_key} className={`hist-result ${r.predicted_positive ? "positive" : "negative"}`}>
              <div className="top">
                <strong>{DISEASE_NAME[r.disease]}</strong>
                <span className={`decision-pill ${r.predicted_positive ? "positive" : "negative"}`}>
                  {r.predicted_positive ? "At or above threshold" : "Below threshold"}
                </span>
              </div>
              <dl className="meta-grid">
                <dt>Estimated probability</dt>
                <dd className="num">{shown.probability}</dd>
                <dt>Screening threshold</dt>
                <dd className="mono">{shown.threshold}</dd>
                <dt>Not provided</dt>
                <dd>{r.imputed_features.length} inputs</dd>
                <dt>Model</dt>
                <dd className="mono">{r.model_version}</dd>
              </dl>
            </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function SubmissionCard({
  item,
  open,
  onToggle,
  onDeleted,
}: {
  item: HistorySubmission;
  open: boolean;
  onToggle: () => void;
  onDeleted: (id: string) => void;
}) {
  const [detail, setDetail] = useState<HistoryDetail | null>(null);
  const [meta, setMeta] = useState<FeatureMeta[] | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const trashRef = useRef<HTMLButtonElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  const deleteRef = useRef<HTMLButtonElement>(null);
  const restoreToTrash = useRef(false);

  // Loading is derived: the drawer is open, nothing has arrived yet and nothing has failed.
  const loading = open && !detail && !detailError;

  useEffect(() => {
    if (!open || detail || detailError) return;
    let cancelled = false;
    Promise.all([getHistoryDetail(item.submission_id), loadMeta(item.mode).catch(() => null)])
      .then(([d, m]) => {
        if (cancelled) return;
        setDetail(d);
        setMeta(m);
      })
      .catch((e) => {
        if (!cancelled) setDetailError(messageOf(e));
      });
    return () => {
      cancelled = true;
    };
  }, [open, detail, detailError, item.submission_id, item.mode]);

  // Focus management for the inline confirm: Cancel gets focus when it opens (the safe choice);
  // cancelling returns focus to the trash button that opened it.
  useEffect(() => {
    if (confirming) {
      cancelRef.current?.focus();
    } else if (restoreToTrash.current) {
      restoreToTrash.current = false;
      trashRef.current?.focus();
    }
  }, [confirming]);

  function cancelConfirm() {
    if (deleting) return;
    restoreToTrash.current = true;
    setConfirming(false);
  }

  async function remove() {
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteHistoryItem(item.submission_id);
      onDeleted(item.submission_id);
    } catch (e) {
      // Already gone elsewhere: treat as deleted so the list stays truthful.
      if (e instanceof ApiError && e.status === 404) onDeleted(item.submission_id);
      else {
        setDeleteError(messageOf(e));
        setDeleting(false);
        requestAnimationFrame(() => deleteRef.current?.focus());
      }
    }
  }

  return (
    <motion.article
      layout="position"
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.97 }}
      whileHover={{ y: -2 }}
      transition={SPRING_GENTLE}
      className="glass hist-card"
    >
      <div className="hist-top">
        <button
          type="button"
          id={mainButtonId(item.submission_id)}
          className="hist-main"
          aria-expanded={open}
          onClick={onToggle}
        >
          <span className="hist-meta">
            <span className={`hist-title${item.patient_name ? "" : " unnamed"}`}>
              {item.patient_name || "Unnamed assessment"}
            </span>
            <span className="mode-badge">Mode {item.mode}</span>
          </span>
          <span className="hist-when">{formatWhen(item.created_at)}</span>
          <span className="hist-pills">
            {item.results.map((r) => (
              <DiseasePill key={r.config_key} disease={r.disease} probability={r.probability} positive={r.predicted_positive} />
            ))}
          </span>
        </button>

        <div className="hist-actions">
          {confirming ? (
            <div
              className="confirm-inline"
              role="group"
              aria-label="Confirm delete"
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.stopPropagation();
                  cancelConfirm();
                }
              }}
            >
              <span>Delete this assessment?</span>
              <button ref={deleteRef} type="button" className="btn-danger" onClick={remove} disabled={deleting}>
                {deleting ? (
                  <>
                    <Loader2 size={13} className="spin" aria-hidden />
                    <span className="sr-only">Deleting…</span>
                  </>
                ) : (
                  "Delete"
                )}
              </button>
              <button ref={cancelRef} type="button" className="btn-ghost" onClick={cancelConfirm} disabled={deleting}>
                Cancel
              </button>
            </div>
          ) : (
            <button
              ref={trashRef}
              type="button"
              className="icon-btn"
              aria-label={`Delete assessment: ${item.patient_name || "unnamed"}, ${formatWhen(item.created_at)}`}
              onClick={() => {
                setDeleteError(null);
                setConfirming(true);
              }}
            >
              <Trash2 size={16} aria-hidden />
            </button>
          )}
          <button type="button" className="icon-btn" aria-label={open ? "Hide details" : "Show details"} onClick={onToggle}>
            <motion.span
              animate={{ rotate: open ? 180 : 0 }}
              transition={{ duration: 0.2, ease: EASE_OUT_EXPO }}
              style={{ display: "inline-flex" }}
            >
              <ChevronDown size={18} aria-hidden />
            </motion.span>
          </button>
        </div>
      </div>

      {deleteError && (
        <div className="banner banner-error" role="alert" style={{ marginTop: 12 }}>
          <AlertCircle size={16} />
          <span>{deleteError}</span>
        </div>
      )}

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={FLOW}
            style={{ overflow: "hidden" }}
          >
            <div className="hist-drawer">
              {loading && (
                <div className="stack" aria-busy="true">
                  <span className="sr-only">Loading details…</span>
                  <div className="skeleton" style={{ height: 14, width: "40%" }} />
                  <div className="skeleton" style={{ height: 70 }} />
                </div>
              )}
              {detailError && (
                <div className="banner banner-error" role="alert">
                  <AlertCircle size={16} />
                  <div>
                    <strong>{detailError}</strong>
                    <div>
                      <button
                        type="button"
                        className="btn-ghost"
                        style={{ marginTop: 8 }}
                        onClick={() => setDetailError(null)}
                      >
                        <RotateCcw size={13} aria-hidden /> Try again
                      </button>
                    </div>
                  </div>
                </div>
              )}
              {detail && <DetailPanel detail={detail} meta={meta} />}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.article>
  );
}

const mainButtonId = (submissionId: string) => `hist-main-${submissionId}`;

export default function HistoryView() {
  const [items, setItems] = useState<HistorySubmission[]>([]);
  const [cursor, setCursor] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);
  const [clearError, setClearError] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const alive = useRef(true);
  // Bumped by loadFirst / clearAll: any page request started under an older generation is ignored,
  // so a slow "Load more" can never append stale rows after a reload or a clear.
  const generation = useRef(0);
  const loadMoreInFlight = useRef(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const clearBtnRef = useRef<HTMLButtonElement>(null);
  const clearCancelRef = useRef<HTMLButtonElement>(null);
  const restoreToClear = useRef(false);

  // Async part of the first-page load: state is only set after the request settles, so the mount effect
  // can call it directly. Returns early if a newer load / clear has started meanwhile.
  const fetchFirst = useCallback(async (gen: number) => {
    try {
      const page = await getHistory(PAGE_SIZE);
      if (!alive.current || gen !== generation.current) return;
      setItems(page.items);
      setCursor(page.items.length > 0 ? page.next_before_id : null);
      setError(null);
    } catch (e) {
      if (alive.current && gen === generation.current) setError(messageOf(e));
    } finally {
      if (alive.current && gen === generation.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    alive.current = true;
    void fetchFirst(++generation.current);
    return () => {
      alive.current = false;
    };
  }, [fetchFirst]);

  /** Full reload (the "Try again" for a failed first page). */
  function loadFirst() {
    const gen = ++generation.current;
    loadMoreInFlight.current = false;
    setLoading(true);
    setLoadingMore(false);
    setError(null);
    setLoadMoreError(null);
    void fetchFirst(gen);
  }

  // Mirrors of the latest list state for async callbacks (e.g. a delete that resolves after other
  // deletes have already changed the list).
  const itemsRef = useRef(items);
  const cursorRef = useRef(cursor);
  useEffect(() => {
    itemsRef.current = items;
    cursorRef.current = cursor;
  }, [items, cursor]);

  /** Loads the next page; its errors stay local to the "Load more" area and its retry. */
  async function loadMore() {
    const before = cursorRef.current;
    if (before === null || loadMoreInFlight.current) return;
    const gen = generation.current;
    loadMoreInFlight.current = true;
    setLoadingMore(true);
    setLoadMoreError(null);
    try {
      const page = await getHistory(PAGE_SIZE, before);
      if (!alive.current || gen !== generation.current) return;
      const seen = new Set(itemsRef.current.map((i) => i.submission_id));
      const fresh = page.items.filter((i) => !seen.has(i.submission_id));
      const nextCursor = page.items.length > 0 ? page.next_before_id : null; // empty page: nothing further
      itemsRef.current = [...itemsRef.current, ...fresh];
      cursorRef.current = nextCursor;
      setItems((prev) => {
        const known = new Set(prev.map((i) => i.submission_id));
        return [...prev, ...fresh.filter((i) => !known.has(i.submission_id))];
      });
      setCursor(nextCursor);
    } catch (e) {
      if (alive.current && gen === generation.current) setLoadMoreError(messageOf(e));
    } finally {
      if (gen === generation.current) {
        loadMoreInFlight.current = false;
        if (alive.current) setLoadingMore(false);
      }
    }
  }

  // Clear-all confirm: Cancel gets focus on open; cancelling restores focus to the trigger.
  useEffect(() => {
    if (confirmClear) {
      clearCancelRef.current?.focus();
    } else if (restoreToClear.current) {
      restoreToClear.current = false;
      clearBtnRef.current?.focus();
    }
  }, [confirmClear]);

  function cancelClear() {
    if (clearing) return;
    restoreToClear.current = true;
    setConfirmClear(false);
  }

  async function clearAll() {
    const gen = ++generation.current; // invalidate any in-flight page request
    loadMoreInFlight.current = false;
    setLoadingMore(false);
    setClearing(true);
    setClearError(null);
    try {
      const res = await clearHistory();
      if (!alive.current || gen !== generation.current) return;
      setItems([]);
      setCursor(null);
      setOpenId(null);
      setError(null);
      setLoadMoreError(null);
      setNotice(res.deleted_rows > 0 ? "Cleared all saved assessments." : "Nothing to clear.");
      setConfirmClear(false);
      requestAnimationFrame(() => headingRef.current?.focus());
    } catch (e) {
      if (alive.current && gen === generation.current) setClearError(messageOf(e));
    } finally {
      if (alive.current && gen === generation.current) setClearing(false);
    }
  }

  function handleDeleted(id: string) {
    const current = itemsRef.current;
    const index = current.findIndex((i) => i.submission_id === id);
    const remaining = current.filter((i) => i.submission_id !== id);
    itemsRef.current = remaining;
    setItems((prev) => prev.filter((i) => i.submission_id !== id));
    setOpenId((cur) => (cur === id ? null : cur));
    // Every loaded row is gone but the server has older ones: fetch the next page rather than
    // showing the empty state.
    if (remaining.length === 0 && cursorRef.current !== null) void loadMore();
    // Move focus to the next card (or the previous one if the last was deleted); with none left,
    // fall back to the page heading.
    const target = remaining[Math.min(Math.max(index, 0), remaining.length - 1)];
    requestAnimationFrame(() => {
      const el = target ? document.getElementById(mainButtonId(target.submission_id)) : null;
      (el ?? headingRef.current)?.focus();
    });
  }

  const showEmpty = !loading && !error && items.length === 0 && cursor === null;
  const showClearAll = !loading && (items.length > 0 || cursor !== null);

  return (
    <>
      <div className="page-head">
        <div className="eyebrow">History</div>
        <h1 ref={headingRef} tabIndex={-1}>
          Past assessments
        </h1>
        <p>
          Assessments you chose to save, newest first. Each one lists the three conditions separately — there is no
          combined score. History is kept for this browser only and is not protected by a login.
        </p>
      </div>

      <div className="hist-toolbar">
        <span className="mono" style={{ color: "var(--faint)" }} role="status">
          {loading ? "Loading…" : `${items.length} shown${cursor !== null ? " · more available" : ""}`}
        </span>
        {showClearAll &&
          (confirmClear ? (
            <div
              className="confirm-inline"
              role="group"
              aria-label="Confirm clear all"
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.stopPropagation();
                  cancelClear();
                }
              }}
            >
              <span>Permanently delete all saved assessments?</span>
              <button type="button" className="btn-danger" onClick={clearAll} disabled={clearing}>
                {clearing ? (
                  <>
                    <Loader2 size={13} className="spin" aria-hidden />
                    <span className="sr-only">Clearing…</span>
                  </>
                ) : (
                  "Yes, clear all"
                )}
              </button>
              <button
                ref={clearCancelRef}
                type="button"
                className="btn-ghost"
                onClick={cancelClear}
                disabled={clearing}
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              ref={clearBtnRef}
              type="button"
              className="btn-ghost"
              onClick={() => {
                setClearError(null);
                setConfirmClear(true);
              }}
            >
              <Trash2 size={14} aria-hidden /> Clear all history
            </button>
          ))}
      </div>

      {clearError && (
        <div className="banner banner-error" role="alert" style={{ marginBottom: 14 }}>
          <AlertCircle size={16} />
          <span>{clearError}</span>
        </div>
      )}

      {notice && items.length === 0 && (
        <div className="banner banner-info" role="status" style={{ marginBottom: 14 }}>
          <HistoryIcon size={16} aria-hidden />
          <span>{notice}</span>
        </div>
      )}

      {error && (
        <div className="banner banner-error" role="alert" style={{ marginBottom: 14 }}>
          <AlertCircle size={16} />
          <div>
            <strong>{error}</strong>
            <div>
              <button type="button" className="btn-ghost" style={{ marginTop: 8 }} onClick={() => void loadFirst()}>
                <RotateCcw size={13} aria-hidden /> Try again
              </button>
            </div>
          </div>
        </div>
      )}

      {loading ? (
        <div className="stack" aria-busy="true">
          {[0, 1, 2].map((i) => (
            <div key={i} className="glass hist-card">
              <div className="skeleton" style={{ height: 14, width: "30%" }} />
              <div className="skeleton" style={{ height: 30, marginTop: 14 }} />
            </div>
          ))}
        </div>
      ) : showEmpty ? (
        <div className="glass empty">
          <div className="empty-icon" aria-hidden>
            <HistoryIcon size={26} />
          </div>
          <h2 className="empty-title">No saved assessments yet</h2>
          <p>
            Run an assessment with “Save this assessment to history” selected and it will appear here for later
            review.
          </p>
        </div>
      ) : (
        <div className="stack">
          <AnimatePresence initial={false} mode="popLayout">
            {items.map((item) => (
              <SubmissionCard
                key={item.submission_id}
                item={item}
                open={openId === item.submission_id}
                onToggle={() => setOpenId((cur) => (cur === item.submission_id ? null : item.submission_id))}
                onDeleted={handleDeleted}
              />
            ))}
          </AnimatePresence>
          {loadMoreError && (
            <div className="banner banner-error" role="alert">
              <AlertCircle size={16} />
              <div>
                <strong>Could not load more assessments. {loadMoreError}</strong>
                <div>
                  <button type="button" className="btn-ghost" style={{ marginTop: 8 }} onClick={() => void loadMore()}>
                    <RotateCcw size={13} aria-hidden /> Try again
                  </button>
                </div>
              </div>
            </div>
          )}
          {cursor !== null && !loadMoreError && (
            <div style={{ display: "flex", justifyContent: "center" }}>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => void loadMore()}
                // aria-disabled (not disabled) keeps keyboard focus on the button while the page loads.
                aria-disabled={loadingMore || undefined}
                aria-busy={loadingMore || undefined}
              >
                {loadingMore ? (
                  <>
                    <Loader2 size={14} className="spin" aria-hidden /> Loading…
                  </>
                ) : (
                  "Load more"
                )}
              </button>
            </div>
          )}
        </div>
      )}
    </>
  );
}
