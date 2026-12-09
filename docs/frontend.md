# Frontend

> Next.js frontend, implemented in Phases 3A–3C. It talks only to the `/v2/*` API (see [api-and-database.md](api-and-database.md)); the V1 prototype it replaced has been retired from the whole repository. Status: light redesign applied in Phase 3C, followed by a security / accessibility hardening pass; **type-checks, lints and builds cleanly** (`npx tsc --noEmit`, `npm run lint`, `npm run build`) and `npm audit` reports 0 vulnerabilities; data shapes were checked against the live backend. A visual/browser pass and end-to-end verification are still outstanding (Phase 4).

## 1. Stack and setup

| Item | Value |
|---|---|
| Framework | Next.js `^16.5.1` (App Router, Turbopack), React / React DOM `^19.3.1` (matching the React 19 that the App Router runs), `@types/react` / `@types/react-dom` `^19`, TypeScript 5.5.4 (`strict`) |
| Linting | ESLint 9 flat config (`eslint.config.mjs`) with `eslint-config-next` `core-web-vitals` + `typescript` presets (includes the React Hooks / React Compiler rules); `npm run lint` runs `eslint .` |
| Type-check scope | `tsconfig.json` includes `**/*.ts`, `**/*.tsx`, `next-env.d.ts` and `.next/types`, so `components/` and `lib/` are always checked |
| UI libraries | `framer-motion` (animation), `lucide-react` (icons) |
| Styling | Plain global CSS design tokens in `app/globals.css` (no Tailwind / CSS modules) |
| Fonts | Inter (all UI text), JetBrains Mono (timestamps, metadata); tabular numerals on all numbers |
| API base URL | `NEXT_PUBLIC_API_BASE_URL`, default `http://127.0.0.1:8000` (development convenience). A production build/start without it prints a loud warning from `next.config.js`, and the production bundle logs a `console.warn` at module init (`lib/api.ts`). The value is inlined at build time, so rebuild after changing it. |
| Per-user history | `lib/clientId.ts` keeps a random id in `localStorage` (`hra_client_id`); `lib/api.ts` sends it as `X-Client-ID` on every request |
| Path alias | `@/*` → `frontend/*` (`tsconfig.json`) |

```
cd frontend
npm install
npm run dev        # http://localhost:3000
npm run build      # production build
npm run lint       # ESLint (flat config)
npx tsc --noEmit   # type check
npm audit          # should report 0 vulnerabilities
```

The backend must be running (`uvicorn backend.api.main:app`). Its CORS origins come from `CORS_ORIGINS` (default `localhost:3000` / `127.0.0.1:3000`); set it to the deployed frontend origin when hosting.

### Security headers (`next.config.js`)

`poweredByHeader: false` (no `X-Powered-By`), and `headers()` applies to every route (`/:path*`, including static assets):

| Header | Value |
|---|---|
| `Content-Security-Policy` | `default-src 'self'; connect-src 'self' <API origin>; img-src 'self' data:; font-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'` |
| `X-Content-Type-Options` | `nosniff` |
| `Referrer-Policy` | `no-referrer` |
| `Permissions-Policy` | `camera=(), microphone=(), geolocation=()` |
| `X-Frame-Options` | `DENY` |
| `Strict-Transport-Security` | `max-age=31536000; includeSubDomains` — **production only** |

The API origin in `connect-src` is derived from `NEXT_PUBLIC_API_BASE_URL` (default `http://127.0.0.1:8000`). In development only, `script-src` adds `'unsafe-eval'` and `connect-src` adds `ws: wss:` (Next dev server / React Refresh / HMR). Fonts are self-hosted by `next/font`, so no external font origin is needed.

Limitation: the App Router injects inline bootstrap / RSC payload scripts, so `script-src` keeps `'unsafe-inline'`; removing it would require a per-request nonce (middleware + dynamic rendering), which this static single-page app does not use. Verified with `npm run build` + `next start`: all headers present on `/` and on `/_next/static/*`, the production chunks contain no `eval` / `new Function`, and a headless Edge load hydrated the page and issued the API request with no CSP violation reported.

**Per-browser history:** the first time the app runs in a browser it generates an id with `crypto.randomUUID()` (random-hex fallback) and stores it under `hra_client_id`. Every API call carries it as `X-Client-ID`, so each browser sees only its own saved assessments, with no login. It is not authentication, and clearing site data or using another browser starts a fresh, empty history.

## 2. Structure

```
frontend/
├── next.config.js        # poweredByHeader off, security headers / CSP, API-URL build warning
├── eslint.config.mjs     # ESLint flat config (eslint-config-next core-web-vitals + typescript)
├── app/
│   ├── layout.tsx        # fonts, Hale metadata (title template, Open Graph, theme colour)
│   ├── page.tsx          # "/": Hale landing page (server component; styles in landing.css)
│   ├── landing.css       # landing-only styles (lp- prefix)
│   ├── app/page.tsx      # "/app": screening workspace (tab state, assessment orchestration, sample profiles)
│   ├── app/layout.tsx    # "/app" metadata ("Screening workspace · Hale")
│   └── globals.css       # design tokens + clinical theme (v3 block at the end overrides the earlier tokens)
├── components/
│   ├── Navbar.tsx                 # TopBar (brand + research badge) and the vertical sidebar tabs
│   ├── ModeToggle.tsx             # Mode A / Mode B segmented control (layoutId pill)
│   ├── AssessmentForm.tsx         # intake panel: section tabs, backend-driven fields, sticky action bar
│   ├── ResultsPanel.tsx           # risk summary, three risk tiles (tabs), selected-condition detail; empty + loading states
│   ├── WearableImport.tsx         # smartwatch CSV import dialog (upload / samples, 7-day chart, apply values)
│   ├── ThresholdGauge.tsx         # animated probability bar with a pin at the locked threshold (compact variant for tiles)
│   ├── ShapDivergingChart.tsx     # diverging bars (relative magnitude only)
│   ├── HistoryView.tsx            # saved assessments: list, detail drawer, delete, clear all
│   └── ModelPerformanceView.tsx   # offline evaluation for all six configurations
└── lib/
    ├── types.ts          # interfaces mirroring backend/api/v2/schemas.py and router responses
    ├── api.ts            # typed client for every /v2 endpoint used + ApiError mapping
    ├── form.ts           # builds request `inputs` from backend field metadata; number formatting
    ├── labels.ts         # display-only labels (education levels, capitalised options)
    └── motion.ts         # shared spring / flow transitions
```

There are two routes: `/` is the landing page (static, links to `/app`, and pings the API on load so a sleeping Render instance wakes up; see `components/ApiWarmup.tsx`) and `/app` is the workspace. The workspace's three tabs are client-side views, not URLs. Branding: `components/HaleMark.tsx` (same artwork as `app/icon.svg`). Deployment: [deployment.md](deployment.md).

## 3. API usage

| Call (in `lib/api.ts`) | Endpoint | Used by |
|---|---|---|
| `getFeatures(mode)` | `GET /v2/features/{mode}` | `page.tsx` (form), `HistoryView` (labels/units for stored inputs) |
| `predict(body)` | `POST /v2/predict` | `page.tsx` |
| `getHistory(limit, beforeId)` | `GET /v2/history?limit&before_id` | `HistoryView` |
| `getHistoryDetail(id)` | `GET /v2/history/{id}` | `HistoryView` |
| `deleteHistoryItem(id)` | `DELETE /v2/history/{id}` | `HistoryView` |
| `clearHistory()` | `DELETE /v2/history?confirm=true` | `HistoryView` |
| `getModelMetrics()` | `GET /v2/model-metrics` | `ModelPerformanceView` |
| `getModelVisuals()` | `GET /v2/model-visuals` | `ModelPerformanceView` (charts) |
| `summarizeWearable(csv)` | `POST /v2/wearable/summary` (`text/csv`) | `WearableImport` |

`ApiError` (`status`, backend `code`, `details`) turns failures into readable messages. The backend error body is `{"error": code, "message": str, ...}`; the client branches on `error`:

- network failure → "Cannot reach the assessment service"; **timeout** (`AbortSignal.timeout`: 30 s for every call, 60 s for `/v2/predict`) → "did not respond within N seconds";
- 422 → per-field messages from FastAPI's `detail` array (the `inputs.` path is stripped); if no field list is present the generic message is shown instead;
- 413 → "The request was too large"; 429 → "Too many requests", with "try again in N seconds" from a `Retry-After` header (seconds or HTTP date) when present;
- 503 → `v2_unavailable`: "The assessment models are currently unavailable"; `v2_history_unavailable`: "Saved history is temporarily unavailable"; other: generic "temporarily unavailable";
- string `detail` (e.g. 404) or a backend `message` for other 4xx is passed through; 5xx → generic message with the request id.

Backend `details` arrays are **never** shown to users.

## 4. Views

### 4.1 Assessment

**Layout (v3, single screen).** On desktop the Assessment view fills the viewport below the top bar and never scrolls as a page: the **intake panel** (left, 380–460 px) and the **results column** (right) scroll independently.

- *Intake panel:* title row with **Smartwatch** (opens the import dialog) and a **Sample…** picker; the Mode A/B switch; **section tabs** (Patient, Vitals, Lifestyle, and Laboratory in Mode B), each showing "filled / total" and turning red when it holds a validation error. Fields are laid out two per row. A failed submit jumps to the first section with an error and focuses the field. The **action bar** is always visible at the bottom: save-to-history checkbox, privacy note, Clear, and **Run assessment** (which shows how many required fields are still empty).
- *Results column:* before the first run, placeholder tiles plus a three-step guide; while running, skeleton tiles; afterwards a **Risk summary** bar (how many conditions are at/above threshold, mode, time, saved state), three **risk tiles** side by side (condition, status chip, probability, threshold, compact gauge) and a **detail pane** for the selected tile (key contributing factors + "About this estimate": definition, model, warnings, missing and ignored inputs). The tiles are a WAI-ARIA tablist (arrow keys, Home/End); the first condition at/above threshold is selected by default.
- *Smartwatch:* applied values get a watch badge next to the field label until the user edits them; a dismissible notice states how many values were applied. Factors that came from the watch are named under the chart. See [wearable-data.md](wearable-data.md).
- Below 1400 px the sidebar collapses to icons; below 980 px the layout stacks (intake, then results) and the page scrolls normally.

The rules below are unchanged from v2.

- **Mode A / Mode B** toggle (spring-animated pill; radiogroup with roving tabindex and arrow keys). The toggle (and the nudge's "Switch to Mode A") is **disabled while a prediction is running**; switching mode clears the displayed result and error, and any in-flight response is ignored via a request-generation counter. The form is rendered entirely from `GET /v2/features/{mode}`: labels, units, bounds, enum options and required markers come from the backend, so no field list or encoding table is duplicated in TypeScript. Field metadata is loaded once per mode; loading and error state are tracked **per mode**, only one request per mode is in flight, and a failed mode waits for "Try again" instead of retrying in a loop. Fields are only *grouped* for layout (profile, vitals, lifestyle); any field not in a known group falls into the collapsible **Laboratory biomarkers** section (animated expand/collapse; opens automatically when a sample fills it).
- Required: `age`, `gender`, `bmi`. Everything else is optional; empty fields are omitted from the request and the backend sends them to the model as missing. Client-side checks use the backend's hard bounds; the backend remains authoritative (422 messages are shown too).
- Numeric fields are `type="text" inputMode="decimal"` (numeric keypad on mobile). Browsers blank out unparseable `type="number"` input (e.g. `1e`), which used to drop it silently or show "Required"; now the raw text is validated by `buildInputs` (plain decimal / exponent syntax only — hex, `Infinity`, commas are rejected) and reported as **"Enter a number"**. On a failed submit, focus moves to the first invalid field.
- **Quick-fill sample profiles** (lower/higher-risk, per mode) are demonstration data in `page.tsx`; their option strings are the backend's allowed values.
- "Save this assessment to history" (default on) sends `save_to_history`. While it is checked, an animated optional **Patient name** field appears (placeholder "e.g., Aarav Sharma"); the trimmed name is sent as `patient_name` only when saving is on and the field is non-empty. A short **privacy note** sits under the checkbox: saved history is tied to this browser only and not protected by a login, so real patient names should not be saved on a shared computer (also linked to the name field via `aria-describedby`).
- **Clear** ("Clear form and results") resets the values, the patient name, the displayed result / error and invalidates any in-flight prediction.
- **Missing-labs nudge:** in Mode B, when fewer than 4 laboratory fields are filled, a soft-amber, non-blocking banner explains that Mode A gives a more reliable estimate without lab results, with a one-click "Switch to Mode A" button (Phase 2 found Mode B estimates drift lower when labs are omitted).
- **Results**: three independent estimates (CVD, Diabetes, Hypertension) shown as tiles plus one detail pane (see Layout above). There is **no overall score or composite tier anywhere**.
  - *Decision pill*: "At or above screening threshold" (coral) / "Below screening threshold" (emerald), from `decision_label`.
  - *Estimated probability* with an animated bar and a pin at the locked threshold (adaptive scale so low probabilities stay readable). Probability and threshold are both shown as percentages by one formatter, `formatProbabilityAndThreshold` (`lib/form.ts`), used by the card, the gauge and the History detail: it starts at 1 decimal (≥10%) / 2 decimals (<10%) and adds decimals until the displayed numbers agree with the decision, so a "below threshold" result never shows a probability that rounds up to the threshold (and vice versa).
  - *What this estimates*: the backend's `target_definition` (e.g. CVD is a self-reported prior diagnosis).
  - *Key Contributing Factors*: a diverging bar chart centred at 0 (right = raises model output, left = lowers it). **Relative magnitude only**: no `%`, no numeric probability, never described as a change in probability. An expandable "How to read this chart" shows `output_space`, `method`, `reference_population` and `notice`. Features the user did not provide are labelled "not provided".
  - *Model Notes* (collapsible, **hidden when empty**): `warnings`, "Provided but not used for this condition" (`ignored_inputs`, e.g. blood pressure for Hypertension, HbA1c/glucose for Diabetes B) and "Missing fields" (`imputed_features`, only when any). Algorithm, version, artifact hash and the locked threshold are no longer shown.
  - *What this estimates* shows the backend definition with survey/guideline codes such as "(NHANES MCQ160B-F)" stripped for display. "How to read this chart" is a plain two-sentence explanation (relative influence within the chart only; not a percentage-point change in probability; not cause and effect); the technical block (output space, method, reference) is not shown.
  - Top-level `warnings`, `input_adjustments` (e.g. age top-coding), a "Saved to history" note and the research-prototype `disclaimer` are shown under the cards.
  - After a successful assessment, a polite live region announces "Assessment complete…" and focus moves to the "Assessment results" heading (`tabIndex=-1`).

### 4.2 History

Newest first with cursor pagination ("Load more", using `next_before_id`; duplicates are filtered). "Load more" has its own error message and retry (it does not reload the list); a request-generation counter makes reload / clear-all discard any stale "Load more" response; an **empty page is treated as the end** of the history. If every loaded row is deleted while older rows remain, the next page is fetched automatically instead of showing the empty state, which now appears only when nothing is loaded and no cursor remains; "Clear all history" stays available whenever more rows exist. Each card shows the **patient name as its title** (or "Unnamed assessment" when none was saved), the local-time timestamp, a `Mode A`/`Mode B` badge and three compact per-condition pills (probability plus decision colour). Expanding a card calls `GET /v2/history/{id}` and shows the patient name, the submitted inputs (labels/units from the feature metadata, enums capitalised, education decoded) and, per condition, probability, locked threshold, decision and number of missing inputs. A single submission is deleted with an inline "Delete this assessment? Delete / Cancel" step (a 404 is treated as already deleted); "Clear all history" uses an inline confirmation and sends `?confirm=true`; its result reads "Cleared all saved assessments." or "Nothing to clear." when 0 rows were deleted. Both inline confirms move focus to **Cancel** when opened, support **Escape** to cancel, and return focus to the button that opened them; after a delete, focus moves to the next card (or previous, or the page heading). Empty, error and detail-load-error states have retries. The card's expand button contains only phrasing content (`<span>`s, no `<div>` inside `<button>`).

### 4.3 Model Performance

A visual dashboard (`ModelPerformanceView.tsx` + hand-built SVG charts in `PerformanceCharts.tsx`, no chart library). It fetches `GET /v2/model-metrics` and `GET /v2/model-visuals` in parallel; the charts are an enhancement, so if `/v2/model-visuals` fails the metric cards and tables still render with a notice.

- **Selector:** condition (CVD / Diabetes / Hypertension) and mode (A / B) as two keyboard-navigable radio groups (arrow keys, Home/End), plus a meta line (model, test n, prevalence, locked threshold).
- **1. Headline cards:** ROC-AUC (with the Hosmer–Lemeshow reading: acceptable / excellent / outstanding), sensitivity ("catches about 8 in 10"), specificity, and Brier score next to the baseline of guessing the average rate, p(1−p).
- **2. Who gets flagged:** a 100-square waffle (largest-remainder rounding, no non-zero group disappears) of TP / FN / FP / TN at the locked threshold, with exact counts and a plain-language caption.
- **3. ROC curve:** the selected mode, the other mode dashed, the random-guess diagonal and the locked operating point; hovering shows the cut-off, sensitivity and false-alarm rate at that point.
- **4. Risk score separation:** histograms of the estimated risk for people with and without the condition (as a share of each group), the flagged zone and the threshold line; flagged shares come from the exact confusion counts.
- **5. Calibration:** reliability diagram on risk deciles against the perfect-calibration diagonal, with Brier and ECE.
- **6. What the model relies on:** the global SHAP top 10 (mean |SHAP| on the test split, from Stage 1G).
- **Mode A vs Mode B:** a compact comparison table (winner marked in text and colour) and a sentence computed from the numbers; Mode B is never presented as universally better.
- **Methodology and full metric tables:** a collapsed `<details>` with the caveats from the API, the threshold rule, the chart notes and the previous per-condition A/B tables with the "B − A" column.
- Every chart has an SVG `<title>` and a text caption/readout, so it is usable without seeing the graphic. No numbers are hard-coded; an error never shows stale data.

## 5. Design system

Clinical, hospital-style theme (v3; replaced the Phase 3C pastel/glass look). The token block at the end of `app/globals.css` overrides the earlier tokens, so History and Model performance inherit it without component changes.

- **Shell:** dark hospital-blue top bar (`#084c8d`) with the product name and a "Research prototype · not for diagnosis" badge; white sidebar with icon + label + hint per section and a blue indicator on the active one; light grey-blue canvas `#eef2f6`. No background animation or blur.
- **Surfaces:** white cards with a 1 px `#d9e1ea` border and minimal shadow; 10 px card radius, 7–8 px on inputs, buttons and chips.
- **Semantics:** hospital blue `#0b63b6` = primary action, selection and focus ring; clinical red `#c8312b` = at/above threshold and *raises model output*; clinical green `#2e8540` = below threshold and *lowers model output*; amber = warnings and low-accuracy data; sky blue = smartwatch-derived data; indigo = Mode B.
- **Type:** Inter for all UI text (14 px base), JetBrains Mono for timestamps/metadata; tabular numerals on probabilities, thresholds and metrics. Small uppercase section labels inside panels.
- **Motion:** kept minimal: short fade between views, staggered tile entrance, animated gauge and factor bars; all respect `prefers-reduced-motion` via `MotionConfig reducedMotion="user"`.

Language stays plain preventive-screening wording ("Estimated Probability", "Screening Threshold", "Key Contributing Factors").
## 6. Accessibility

- `MotionConfig reducedMotion="user"` wraps the app, so Framer Motion honours `prefers-reduced-motion`.
- Navigation uses the full WAI-ARIA **tabs** pattern: `role="tablist"` / `tab` with ids, roving tabindex, ←/→/Home/End with automatic activation, `aria-controls` on the selected tab, and the view wrapped in `role="tabpanel"` labelled by its tab. Tabs keep an `aria-label`, since unselected labels are visually hidden on narrow screens.
- Form fields: errors and range hints have ids and are linked with `aria-describedby`; `aria-invalid` / `aria-required` are set; the asterisk is `aria-hidden` with a visually hidden "(required)". Chip groups are `role="radiogroup"` labelled via `aria-labelledby` (no `<label for>` on a div), with roving tabindex and arrow keys. Field descriptions are reached through an info **button** (`aria-expanded`), not a title-only tooltip, and stay in the DOM (visually hidden when collapsed) for `aria-describedby`.
- The SHAP chart gives each row screen-reader text for its direction ("raises / lowers model output", and which factor is strongest); the bars themselves are `aria-hidden`.
- The threshold gauge's accessible name includes the decision ("at or above / below the screening threshold of …").

## 7. Display labels (`lib/labels.ts`)

Display-only; values sent to the API are unchanged. `education_level` is shown as a select (1 Less than 9th grade, 2 9–11th grade, 3 High school / GED, 4 Some college / AA, 5 College graduate or above) but still submits the numeric code 1–5. Enum options (`male`, `never`, `former`, `high`, …) are shown capitalised but submitted as the backend's lowercase strings. The education wording is a frontend presentation of NHANES `DMDEDUC2` codes, not something the API returns.

## 8. Invariants

- No overall/composite score, tier or combined result; the three conditions are always separate.
- Form content is backend-driven; no duplicated encoding tables.
- SHAP is shown as relative magnitude only; never `%`, never probability points, never causal; precomputed research SHAP is never shown as a user's explanation.
- Mode A vs Mode B is presented as a trade-off.
- The research-prototype / non-diagnostic disclaimer from the API is always displayed with results.

## 9. Known limitations and outstanding work

- Not yet browser-tested end to end (Phase 4); type-check, lint, production build, `npm audit`, header checks and a headless load have been run, but no full manual / screen-reader pass.
- CSP keeps `script-src 'unsafe-inline'` (see Security headers); a nonce-based CSP is not implemented.
- Single route; tabs are not deep-linkable. No authentication (none exists in the backend).
- Quick-fill profiles are illustrative demo values, not clinical examples.
- Letter-case and wording of option labels other than education is derived by capitalising the backend's strings; the backend supplies no display labels.
- The V1 Streamlit dashboard no longer exists (retired in Phase 5).
