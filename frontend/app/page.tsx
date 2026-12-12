import type { Metadata } from "next";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Check,
  ClipboardList,
  Droplet,
  FlaskConical,
  Gauge,
  HeartPulse,
  Lock,
  Scale,
  ShieldAlert,
  Sparkles,
  Watch,
} from "lucide-react";
import ApiWarmup from "@/components/ApiWarmup";
import HaleMark from "@/components/HaleMark";
import {
  HeroEntrance,
  LandingMotionRoot,
  Reveal,
  StaggerRevealGrid,
  StaggerRevealItem,
} from "@/components/MotionReveal";
import "./landing.css";

export const metadata: Metadata = {
  title: { absolute: "Hale — See risk early. Stay hale." },
};

/**
 * Held-out test-set ROC-AUC per condition (Mode A = no labs, Mode B = with labs).
 * Source: GET /v2/model-metrics (backend/ml/evaluation/stage_1f/stage_1f_results.json).
 * Update these if the models are retrained.
 */
const CONDITIONS = [
  {
    key: "cvd",
    icon: HeartPulse,
    name: "Cardiovascular disease",
    what: "Probability of a history of heart failure, coronary heart disease, angina, heart attack or stroke.",
    aucA: "0.82",
    aucB: "0.83",
  },
  {
    key: "diabetes",
    icon: Droplet,
    name: "Diabetes",
    what: "Probability of diabetes by ADA criteria: HbA1c ≥ 6.5%, fasting glucose ≥ 126 mg/dL, or a diagnosis or treatment.",
    aucA: "0.80",
    aucB: "0.84",
  },
  {
    key: "hypertension",
    icon: Gauge,
    name: "Hypertension",
    what: "Probability of high blood pressure (≥ 140/90 mmHg or a diagnosis), estimated without using a blood-pressure reading.",
    aucA: "0.77",
    aucB: "0.79",
  },
];

const STEPS = [
  {
    icon: ClipboardList,
    title: "Enter what you know",
    text: "Age, sex and BMI are required. Add blood pressure, lifestyle and, if available, routine blood tests. Anything left blank is handled for you.",
  },
  {
    icon: Watch,
    title: "Add a week of smartwatch data",
    text: "Optional. Import a watch export and Hale fills resting pulse, activity level, sitting time and BMI for you to review.",
  },
  {
    icon: BarChart3,
    title: "See three clear estimates",
    text: "Heart disease, diabetes and hypertension side by side, each against its own screening threshold, with the factors that drove it.",
  },
];

const FEATURES = [
  {
    icon: Sparkles,
    title: "Explained, not just scored",
    text: "Every estimate shows its key contributing factors (SHAP), so you can see what pushes risk up or down.",
  },
  {
    icon: Scale,
    title: "Calibrated with fixed thresholds",
    text: "Probabilities are calibrated, and each condition has a screening threshold chosen in advance, not adjusted after the fact.",
  },
  {
    icon: FlaskConical,
    title: "Two modes",
    text: "Basic uses 13 everyday measures. Extended + Labs adds 16 routine blood tests when you have them.",
  },
  {
    icon: Watch,
    title: "Smartwatch-ready",
    text: "Import a CSV export today; the same format is designed for a direct sensor feed next.",
  },
  {
    icon: Lock,
    title: "Private by design",
    text: "No account. Smartwatch files are analysed and discarded. History is saved only when you choose, for this browser only.",
  },
  {
    icon: ShieldAlert,
    title: "Honest about limits",
    text: "Model performance is published in the app, along with what each estimate does and does not mean.",
  },
];

/** Illustrative preview values (not a real person). Thresholds are the Mode A screening thresholds. */
const PREVIEW = [
  { name: "Cardiovascular", pct: "6.4%", thr: "11.0%", fill: 0.38, pin: 0.65, positive: false },
  { name: "Diabetes", pct: "24.1%", thr: "16.0%", fill: 0.72, pin: 0.48, positive: true },
  { name: "Hypertension", pct: "38.2%", thr: "44.0%", fill: 0.54, pin: 0.62, positive: false },
];
const PREVIEW_FACTORS = [
  { label: "Waist circumference", value: "104 cm", w: 0.92, up: true },
  { label: "Age", value: "52 years", w: 0.74, up: true },
  { label: "Physical activity", value: "Low", w: 0.46, up: true },
  { label: "Resting pulse", value: "64 bpm", w: 0.3, up: false },
];

/** Seven-day smartwatch illustration: steps (bars) and resting heart rate (dots). */
const WEEK = [
  { d: "Mon", steps: 0.42, hr: 0.55 },
  { d: "Tue", steps: 0.61, hr: 0.5 },
  { d: "Wed", steps: 0.35, hr: 0.6 },
  { d: "Thu", steps: 0.78, hr: 0.42 },
  { d: "Fri", steps: 0.52, hr: 0.48 },
  { d: "Sat", steps: 0.9, hr: 0.38 },
  { d: "Sun", steps: 0.66, hr: 0.44 },
];

function ProductPreview() {
  return (
    <figure className="lp-preview" aria-label="Example of a Hale result screen with illustrative values">
      <div className="lp-preview-bar" aria-hidden>
        <span />
        <span />
        <span />
        <em>hale · screening workspace</em>
      </div>
      <div className="lp-preview-body" aria-hidden>
        <div className="lp-preview-head">
          <div>
            <strong>Risk summary</strong>
            <small>1 of 3 estimates is at or above its screening threshold</small>
          </div>
          <span className="lp-chip">Example</span>
        </div>
        <div className="lp-preview-tiles">
          {PREVIEW.map((t) => (
            <div key={t.name} className={`lp-ptile ${t.positive ? "pos" : "neg"}`}>
              <span className="lp-ptile-name">{t.name}</span>
              <span className="lp-ptile-pct">{t.pct}</span>
              <span className="lp-ptile-thr">threshold {t.thr}</span>
              <span className="lp-ptrack">
                <span className="lp-pfill" style={{ width: `${t.fill * 100}%` }} />
                <span className="lp-ppin" style={{ left: `${t.pin * 100}%` }} />
              </span>
            </div>
          ))}
        </div>
        <div className="lp-preview-factors">
          <div className="lp-pf-title">Diabetes · key contributing factors</div>
          {PREVIEW_FACTORS.map((f) => (
            <div className="lp-pf-row" key={f.label}>
              <span className="lp-pf-label">
                {f.label}
                <small>{f.value}</small>
              </span>
              <span className="lp-pf-plot">
                <span className="lp-pf-center" />
                <span className={`lp-pf-bar ${f.up ? "up" : "down"}`} style={{ width: `${f.w * 50}%` }} />
              </span>
            </div>
          ))}
        </div>
      </div>
      <figcaption className="sr-only">
        Illustrative example: three risk tiles (cardiovascular 6.4% below threshold, diabetes 24.1% above threshold,
        hypertension 38.2% below threshold) and the factors behind the diabetes estimate.
      </figcaption>
    </figure>
  );
}

export default function LandingPage() {
  return (
    <LandingMotionRoot>
      <div className="lp">
      <ApiWarmup />
      <a href="#main" className="lp-skip">
        Skip to content
      </a>
      <header className="lp-header">
        <div className="lp-container lp-header-inner">
          <Link href="/" className="lp-brand" aria-label="Hale home">
            <HaleMark size={32} />
            <span>Hale</span>
          </Link>
          <nav aria-label="Sections" className="lp-nav">
            <a href="#how">How it works</a>
            <a href="#conditions">Conditions</a>
            <a href="#smartwatch">Smartwatch</a>
            <a href="#evidence">Evidence</a>
          </nav>
          <Link href="/app" className="lp-btn lp-btn-primary lp-btn-sm">
            Open workspace <ArrowRight size={15} aria-hidden />
          </Link>
        </div>
      </header>

      <main id="main">
        {/* ------------------------------------------------------------ hero */}
        <section className="lp-hero">
          <div className="lp-container lp-hero-grid">
            <HeroEntrance className="lp-hero-copy">
              <span className="lp-eyebrow">
                <span className="lp-dot" aria-hidden /> Preventive screening · research prototype
              </span>
              <h1>
                See risk early.
                <br />
                <span>Stay hale.</span>
              </h1>
              <p className="lp-lede">
                Hale estimates your risk of <strong>heart disease</strong>, <strong>diabetes</strong> and{" "}
                <strong>hypertension</strong> from everyday health information, and shows what drives each estimate.
              </p>
              <div className="lp-cta-row">
                <Link href="/app" className="lp-btn lp-btn-primary">
                  Start a screening <ArrowRight size={16} aria-hidden />
                </Link>
                <a href="#how" className="lp-btn lp-btn-ghost">
                  See how it works
                </a>
              </div>
              <ul className="lp-checks">
                <li>
                  <Check size={15} aria-hidden /> No sign-up
                </li>
                <li>
                  <Check size={15} aria-hidden /> About two minutes
                </li>
                <li>
                  <Check size={15} aria-hidden /> Smartwatch import
                </li>
              </ul>
            </HeroEntrance>
            <HeroEntrance delay={0.08}>
              <ProductPreview />
            </HeroEntrance>
          </div>
        </section>

        {/* ------------------------------------------------------------ facts */}
        <section className="lp-facts" aria-label="Key facts">
          <Reveal className="lp-container lp-facts-grid">
            <div>
              <strong>3</strong>
              <span>conditions estimated independently</span>
            </div>
            <div>
              <strong>7,809</strong>
              <span>US adults in the NHANES 2021–2023 training data</span>
            </div>
            <div>
              <strong>13 / 29</strong>
              <span>inputs in Basic / Extended + Labs mode</span>
            </div>
            <div>
              <strong>0.77–0.84</strong>
              <span>ROC-AUC on a held-out test set</span>
            </div>
          </Reveal>
        </section>

        {/* ------------------------------------------------------------ how */}
        <section id="how" className="lp-section">
          <div className="lp-container">
            <Reveal className="lp-section-head">
              <span className="lp-kicker">How it works</span>
              <h2>From a few measurements to a clear picture</h2>
            </Reveal>
            <StaggerRevealGrid as="ol" className="lp-steps">
              {STEPS.map((s, i) => (
                <StaggerRevealItem as="li" key={s.title} className="lp-card lp-step">
                  <span className="lp-step-num" aria-hidden>
                    {i + 1}
                  </span>
                  <span className="lp-icon" aria-hidden>
                    <s.icon size={20} />
                  </span>
                  <h3>{s.title}</h3>
                  <p>{s.text}</p>
                </StaggerRevealItem>
              ))}
            </StaggerRevealGrid>
          </div>
        </section>

        {/* ------------------------------------------------------------ conditions */}
        <section id="conditions" className="lp-section lp-section-alt">
          <div className="lp-container">
            <Reveal className="lp-section-head">
              <span className="lp-kicker">Conditions</span>
              <h2>Three estimates, never blended into one score</h2>
              <p>
                Each condition has its own model, its own screening threshold and its own explanation, so one
                result never hides another.
              </p>
            </Reveal>
            <StaggerRevealGrid className="lp-conditions">
              {CONDITIONS.map((c) => (
                <StaggerRevealItem as="article" key={c.key} className="lp-card lp-condition">
                  <span className={`lp-icon lp-icon-${c.key}`} aria-hidden>
                    <c.icon size={20} />
                  </span>
                  <h3>{c.name}</h3>
                  <p>{c.what}</p>
                  <dl className="lp-auc">
                    <div>
                      <dt>Basic</dt>
                      <dd>{c.aucA}</dd>
                    </div>
                    <div>
                      <dt>With labs</dt>
                      <dd>{c.aucB}</dd>
                    </div>
                  </dl>
                  <span className="lp-auc-note">Test-set ROC-AUC</span>
                </StaggerRevealItem>
              ))}
            </StaggerRevealGrid>
          </div>
        </section>

        {/* ------------------------------------------------------------ features */}
        <section className="lp-section">
          <div className="lp-container">
            <Reveal className="lp-section-head">
              <span className="lp-kicker">Why Hale</span>
              <h2>Built to be understood and trusted</h2>
            </Reveal>
            <StaggerRevealGrid className="lp-features">
              {FEATURES.map((f) => (
                <StaggerRevealItem key={f.title} className="lp-feature">
                  <span className="lp-icon" aria-hidden>
                    <f.icon size={18} />
                  </span>
                  <div>
                    <h3>{f.title}</h3>
                    <p>{f.text}</p>
                  </div>
                </StaggerRevealItem>
              ))}
            </StaggerRevealGrid>
          </div>
        </section>

        {/* ------------------------------------------------------------ smartwatch */}
        <section id="smartwatch" className="lp-section lp-section-alt">
          <div className="lp-container lp-split">
            <Reveal>
              <span className="lp-kicker">Smartwatch</span>
              <h2>A week on your wrist, turned into inputs</h2>
              <p>
                Hale reads a smartwatch export, checks its quality (days worn, sensor glitches, charging gaps) and
                suggests values for the assessment. You review and apply them; nothing is stored.
              </p>
              <ul className="lp-list">
                <li>
                  <Check size={15} aria-hidden /> <span>Resting pulse from the median daily resting heart rate</span>
                </li>
                <li>
                  <Check size={15} aria-hidden />{" "}
                  <span>Activity level from workouts, using the same rule as the training survey</span>
                </li>
                <li>
                  <Check size={15} aria-hidden /> <span>Sitting time and BMI from the profile and daily summaries</span>
                </li>
                <li>
                  <ShieldAlert size={15} aria-hidden />{" "}
                  <span>Cuffless blood pressure is shown but never applied by default</span>
                </li>
              </ul>
              <div className="lp-roadmap">
                <span className="lp-tag on">Today: CSV export</span>
                <span className="lp-tag">Next: live sensor feed</span>
              </div>
            </Reveal>
            <Reveal delay={0.08} className="lp-card lp-watch">
              <div className="lp-watch-head" aria-hidden>
                <span className="lp-icon lp-icon-sky">
                  <Watch size={18} />
                </span>
                <div>
                  <strong>Smartwatch summary</strong>
                  <small>7 of 7 valid days · 2,731 readings</small>
                </div>
              </div>
              <div className="lp-week" aria-hidden>
                {WEEK.map((d) => (
                  <div key={d.d} className="lp-week-col">
                    <span className="lp-week-plot">
                      <span className="lp-week-bar" style={{ height: `${d.steps * 100}%` }} />
                      <span className="lp-week-dot" style={{ bottom: `${d.hr * 100}%` }} />
                    </span>
                    <small>{d.d}</small>
                  </div>
                ))}
              </div>
              <div className="lp-watch-values" aria-hidden>
                <div>
                  <span>Resting pulse</span>
                  <strong>62 bpm</strong>
                  <em className="good">Good</em>
                </div>
                <div>
                  <span>Activity</span>
                  <strong>High</strong>
                  <em className="good">Good</em>
                </div>
                <div>
                  <span>Sitting time</span>
                  <strong>540 min/day</strong>
                  <em className="approx">Approximate</em>
                </div>
              </div>
            </Reveal>
          </div>
        </section>

        {/* ------------------------------------------------------------ evidence */}
        <section id="evidence" className="lp-section">
          <div className="lp-container lp-split lp-split-even">
            <Reveal>
              <span className="lp-kicker">Evidence</span>
              <h2>Trained and tested on national survey data</h2>
              <p>
                Models were developed on NHANES 2021–2023, a US national health examination survey. Models and
                settings were chosen by cross-validation on the training data, locked, and only then checked once
                on a held-out test set. There has been no external validation yet.
              </p>
              <p>
                The workspace&apos;s <strong>Model performance</strong> view lists ROC-AUC, PR-AUC, calibration,
                sensitivity and specificity for every model, and how Basic and Extended + Labs mode compare.
              </p>
            </Reveal>
            <Reveal delay={0.08} className="lp-card lp-table-card">
              <table className="lp-table">
                <caption>Held-out test-set ROC-AUC</caption>
                <thead>
                  <tr>
                    <th scope="col">Condition</th>
                    <th scope="col">Basic</th>
                    <th scope="col">With labs</th>
                  </tr>
                </thead>
                <tbody>
                  {CONDITIONS.map((c) => (
                    <tr key={c.key}>
                      <th scope="row">{c.name}</th>
                      <td>{c.aucA}</td>
                      <td>{c.aucB}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="lp-fine">
                ROC-AUC measures how well a model ranks people by risk: 0.5 is chance and 1.0 is perfect.
              </p>
            </Reveal>
          </div>
        </section>

        {/* ------------------------------------------------------------ responsible use */}
        <section className="lp-section lp-section-tight">
          <Reveal className="lp-container">
            <div className="lp-notice">
              <ShieldAlert size={20} aria-hidden />
              <div>
                <h2>Responsible use</h2>
                <p>
                  Hale is a research prototype for preventive screening conversations. It does not diagnose, and
                  its estimates are not medical advice. The models learned from US adults, so estimates for other
                  populations are indicative. Cardiovascular results reflect self-reported diagnoses. Always
                  discuss results with a qualified clinician.
                </p>
              </div>
            </div>
          </Reveal>
        </section>

        {/* ------------------------------------------------------------ final CTA */}
        <section className="lp-final">
          <div className="lp-container lp-final-inner">
            <div>
              <h2>Ready when you are.</h2>
              <p>Three estimates, the reasons behind them, in about two minutes.</p>
            </div>
            <Link href="/app" className="lp-btn lp-btn-light">
              Start a screening <Activity size={16} aria-hidden />
            </Link>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-container lp-footer-inner">
          <div className="lp-brand lp-brand-footer">
            <HaleMark size={26} />
            <span>Hale</span>
            <small>See risk early. Stay hale.</small>
          </div>
          <p>Research prototype · Not a diagnostic device · Data: CDC NHANES 2021–2023</p>
        </div>
      </footer>
    </div>
    </LandingMotionRoot>
  );
}
