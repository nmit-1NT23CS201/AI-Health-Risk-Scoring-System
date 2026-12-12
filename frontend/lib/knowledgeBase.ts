import type { Inputs } from "./types";

export type FactorCategory = "modifiable" | "clinical_marker" | "background";

export interface FactorInfo {
  category: FactorCategory;
  /** What this factor measures and why it relates to heart, blood-sugar and blood-pressure health. */
  plainSummary: string;
  /** General healthy reference context (population guidance, not a personal target). */
  normalContext: string;
  /** Practical, non-diagnostic preventive advice. null for factors that cannot be changed. */
  actionableTip: string | null;
  /** Honest explanation when the model's statistical direction can look surprising. */
  counterIntuitiveNote?: string;
  /**
   * Whether the submitted value is in a range where the tip is relevant. Used by the "What you can
   * focus on" card so tips are only shown for values that actually warrant them.
   */
  concerning?: (value: string | number, submitted: Inputs) => boolean;
}

export const CATEGORY_LABEL: Record<FactorCategory, string> = {
  modifiable: "Lifestyle factor",
  clinical_marker: "Clinical marker",
  background: "Background factor",
};

const num = (v: string | number) => (typeof v === "number" ? v : Number(v));
const isMale = (s: Inputs) => s.gender === "male";

const SURVEY_NOTE =
  "This describes patterns among the people in the survey the model learned from. It is a statistical association, not a cause, and not a reason to change your own numbers in that direction.";

export const KNOWLEDGE_BASE: Record<string, FactorInfo> = {
  // ---------------------------------------------------------------- background
  age: {
    category: "background",
    plainSummary:
      "Age is the strongest single pattern in the data: heart disease, diabetes and high blood pressure all become more common as people get older.",
    normalContext: "Age cannot be changed, which is why regular check-ups matter more as the years go by.",
    actionableTip: null,
  },
  gender: {
    category: "background",
    plainSummary: "Average risk patterns differ between men and women and shift over a lifetime.",
    normalContext: "Sex cannot be changed; it is used only to describe average patterns.",
    actionableTip: null,
  },
  education_level: {
    category: "background",
    plainSummary:
      "A social background measure. It relates to access to care, nutrition and stress across a population; it says nothing about any individual's ability.",
    normalContext: "Not a health target.",
    actionableTip: null,
  },
  poverty_income_ratio: {
    category: "background",
    plainSummary:
      "Household income compared with the poverty line. Across populations it relates to access to healthy food, care and safe places to be active.",
    normalContext: "Not a health target.",
    actionableTip: null,
  },

  // ---------------------------------------------------------------- body size
  bmi: {
    category: "modifiable",
    plainSummary:
      "Body mass index compares weight with height. Carrying excess weight raises the strain on the heart and makes blood sugar and blood pressure harder to control.",
    normalContext:
      "18.5–24.9 kg/m² is the usual healthy range; many guidelines use lower cut-offs (about 23) for South Asian adults.",
    actionableTip:
      "Gradual weight loss of 5–10% through balanced meals and regular activity can improve blood pressure, blood sugar and cholesterol.",
    concerning: (v) => num(v) >= 25,
  },
  waist_circumference: {
    category: "modifiable",
    plainSummary:
      "Waist size reflects fat stored around the organs, which is more closely tied to diabetes and heart risk than weight alone.",
    normalContext: "Commonly under 90 cm for men and under 80 cm for women (South Asian guidance).",
    actionableTip:
      "Walking, strength work and cutting back on sugary drinks and refined snacks tend to reduce waist size first.",
    concerning: (v, s) => num(v) >= (isMale(s) ? 90 : 80),
  },

  // ---------------------------------------------------------------- vitals
  mean_sbp: {
    category: "clinical_marker",
    plainSummary:
      "Systolic blood pressure is the pressure in your arteries when the heart beats. Persistently high pressure strains the heart and blood vessels.",
    normalContext: "Below 120 mmHg is considered normal; 130 mmHg or more is raised.",
    actionableTip:
      "Less salt, more fruit, vegetables and potassium-rich foods, regular activity and limiting alcohol help. Check at home regularly and discuss persistently high readings with a clinician.",
    concerning: (v) => num(v) >= 120,
  },
  mean_dbp: {
    category: "clinical_marker",
    plainSummary:
      "Diastolic blood pressure is the pressure between heartbeats. Together with the systolic value it shows how hard your arteries are working.",
    normalContext: "Below 80 mmHg is considered normal.",
    actionableTip:
      "The same habits that lower systolic pressure help: less salt, regular activity, a healthy weight and limited alcohol.",
    counterIntuitiveNote:
      "In this survey data, higher diastolic pressure can be linked with a lower estimate for some conditions (for example diabetes). Diastolic pressure tends to fall with age while systolic pressure rises, so the two partly stand in for age and treatment. " +
      SURVEY_NOTE.replace("not a reason to change your own numbers in that direction", "not a sign that higher blood pressure protects you"),
    concerning: (v) => num(v) >= 80,
  },
  mean_pulse: {
    category: "clinical_marker",
    plainSummary: "Resting pulse is how fast your heart beats at rest. A consistently high resting pulse can reflect low fitness, stress or other conditions.",
    normalContext: "60–100 beats per minute at rest is the usual range; fitter people are often lower.",
    actionableTip: "Regular aerobic activity, good sleep and managing stress tend to lower resting pulse over time.",
    concerning: (v) => num(v) >= 90,
  },

  // ---------------------------------------------------------------- lifestyle
  smoking_status: {
    category: "modifiable",
    plainSummary: "Smoking damages blood vessels and raises the risk of heart disease, high blood pressure and diabetes.",
    normalContext: "Never smoking is best; the risk falls steadily after quitting.",
    actionableTip:
      "If you smoke, quitting is one of the most effective steps you can take, and counselling or nicotine replacement can double your chances. If you have quit, staying smoke-free keeps those benefits.",
    counterIntuitiveNote:
      "Former smokers can show a higher estimate than current smokers in survey data, because many people quit after a diagnosis or symptoms. " +
      "That describes the group, not a benefit of smoking. " + SURVEY_NOTE,
    concerning: (v) => v === "current" || v === "former",
  },
  alcohol_frequency: {
    category: "modifiable",
    plainSummary: "Whether you have never, formerly or currently drink alcohol. Heavy drinking raises blood pressure, triglycerides and heart risk.",
    normalContext: "Not drinking is the lowest-risk choice; if you drink, guidelines advise staying within low-risk limits.",
    actionableTip:
      "If you drink, keep within low-risk limits and have alcohol-free days. Do not start drinking for health reasons.",
    counterIntuitiveNote:
      "People who stopped drinking (“former”) often stopped because of health problems, so they can show higher estimates than current drinkers in survey data. A lower estimate for current drinkers is not evidence that drinking is protective. " +
      SURVEY_NOTE,
    concerning: (v) => v === "current",
  },
  physical_activity_level: {
    category: "modifiable",
    plainSummary:
      "How often you do moderate or vigorous activity. Regular activity lowers blood pressure, improves blood sugar control and strengthens the heart.",
    normalContext: "At least 150 minutes of moderate activity (such as brisk walking) per week.",
    actionableTip:
      "Build up to about 30 minutes of brisk walking on most days; even short walks after meals help, and any increase is worthwhile.",
    concerning: (v) => v === "low" || v === "moderate",
  },
  sedentary_minutes: {
    category: "modifiable",
    plainSummary: "Time spent sitting each day. Long unbroken sitting is linked with higher blood sugar and heart risk, independent of exercise.",
    normalContext: "Many guidelines suggest limiting prolonged sitting and breaking it up every 30–60 minutes.",
    actionableTip: "Stand or walk for a few minutes every half hour or so, and swap some sitting time for light activity.",
    concerning: (v) => num(v) >= 480,
  },

  // ---------------------------------------------------------------- laboratory
  hba1c: {
    category: "clinical_marker",
    plainSummary: "HbA1c reflects your average blood sugar over roughly the last three months.",
    normalContext: "Below 5.7% is normal; 5.7–6.4% is the prediabetes range; 6.5% or higher is in the diabetes range.",
    actionableTip:
      "Regular activity, fewer sugary drinks and refined carbohydrates, and routine testing help. If yours is 5.7% or more, discuss follow-up with a clinician.",
    concerning: (v) => num(v) >= 5.7,
  },
  fasting_glucose: {
    category: "clinical_marker",
    plainSummary: "Blood sugar after an overnight fast. Persistently raised values signal that the body is struggling to manage sugar.",
    normalContext: "Below 100 mg/dL is normal; 100–125 mg/dL is the prediabetes range; 126 mg/dL or more is in the diabetes range.",
    actionableTip: "Regular activity, a healthy weight and fewer refined carbohydrates help; ask a clinician about repeat testing if above 100 mg/dL.",
    concerning: (v) => num(v) >= 100,
  },
  total_cholesterol: {
    category: "clinical_marker",
    plainSummary: "Total cholesterol is the amount of cholesterol carried in your blood. Too much of the wrong kind builds up in artery walls.",
    normalContext: "Below 200 mg/dL is generally desirable.",
    actionableTip:
      "Favour unsaturated fats (nuts, olive or mustard oil, fish), fibre and less processed food, and stay active. If high, ask a clinician whether treatment is appropriate.",
    counterIntuitiveNote:
      "In this survey data, LOWER total cholesterol is linked with a HIGHER estimate for heart disease and diabetes. That is largely because people who already have these conditions are often on cholesterol-lowering medicines, which lower their numbers. " +
      "It is not a sign that low cholesterol is harmful, or that you should try to raise it. " + SURVEY_NOTE,
    concerning: (v) => num(v) >= 200,
  },
  ldl_cholesterol: {
    category: "clinical_marker",
    plainSummary: "LDL is often called “bad” cholesterol because it is the main kind that builds up in artery walls.",
    normalContext: "Below 100 mg/dL is generally desirable; lower targets apply if you already have heart disease.",
    actionableTip: "Less saturated and trans fat, more fibre (oats, legumes, vegetables) and regular activity help. A clinician can advise if medicine is needed.",
    counterIntuitiveNote:
      "As with total cholesterol, lower LDL can be linked with a higher estimate in survey data, mainly because people with existing disease are often treated with cholesterol-lowering medicines. " + SURVEY_NOTE,
    concerning: (v) => num(v) >= 130,
  },
  hdl_cholesterol: {
    category: "clinical_marker",
    plainSummary: "HDL is often called “good” cholesterol because it helps clear other cholesterol from the blood.",
    normalContext: "Above 40 mg/dL for men and above 50 mg/dL for women is generally desirable.",
    actionableTip: "Regular activity, not smoking, a healthy weight and healthy fats can raise HDL.",
    concerning: (v, s) => num(v) < (isMale(s) ? 40 : 50),
  },
  triglycerides: {
    category: "clinical_marker",
    plainSummary: "Triglycerides are blood fats that rise with sugary food, refined carbohydrates, alcohol and excess weight.",
    normalContext: "Below 150 mg/dL is generally desirable.",
    actionableTip: "Cut back on sugary drinks, sweets and refined carbohydrates, limit alcohol and stay active.",
    concerning: (v) => num(v) >= 150,
  },
  serum_creatinine: {
    category: "clinical_marker",
    plainSummary: "Creatinine is a waste product the kidneys filter out; higher values can mean the kidneys are working less well, which is closely tied to blood pressure and heart health.",
    normalContext: "Normal values depend on age, sex and muscle mass (roughly 0.6–1.3 mg/dL).",
    actionableTip:
      "Keeping blood pressure and blood sugar controlled protects the kidneys. Avoid regular painkillers (NSAIDs) unless a clinician advises them, and discuss unusual results.",
    concerning: (v) => num(v) >= 1.3,
  },
  blood_urea_nitrogen: {
    category: "clinical_marker",
    plainSummary: "Blood urea nitrogen is another kidney-related waste measure; it also changes with hydration and protein intake.",
    normalContext: "Roughly 7–20 mg/dL is the usual range.",
    actionableTip: "Stay well hydrated, and discuss persistently high values with a clinician.",
  },
  serum_uric_acid: {
    category: "clinical_marker",
    plainSummary: "Uric acid is a by-product of food and cell turnover; high levels are linked with gout, kidney problems and higher blood pressure.",
    normalContext: "Roughly 3.5–7.2 mg/dL for men and 2.6–6.0 mg/dL for women.",
    actionableTip: "Limit sugary drinks, alcohol (especially beer) and organ meats, keep a healthy weight and drink enough water.",
    concerning: (v) => num(v) >= 7,
  },
  alt_enzyme: {
    category: "clinical_marker",
    plainSummary: "ALT (SGPT) is a liver enzyme; raised levels are often a sign of fat building up in the liver, which goes with diabetes and heart risk.",
    normalContext: "Up to about 40 U/L is the usual range.",
    actionableTip: "A healthy weight, less alcohol, fewer sugary drinks and regular activity help reduce liver fat.",
    concerning: (v) => num(v) >= 40,
  },
  ast_enzyme: {
    category: "clinical_marker",
    plainSummary: "AST (SGOT) is an enzyme found in the liver and muscles; together with ALT it shows how the liver is doing.",
    normalContext: "Up to about 40 U/L is the usual range.",
    actionableTip: "Limiting alcohol and keeping a healthy weight support the liver; discuss persistently high values with a clinician.",
    concerning: (v) => num(v) >= 40,
  },
  hemoglobin: {
    category: "clinical_marker",
    plainSummary: "Hemoglobin carries oxygen in red blood cells. Low or high levels can reflect nutrition, blood loss or other conditions.",
    normalContext: "Roughly 13–17 g/dL for men and 12–15 g/dL for women.",
    actionableTip: "If it is low, discuss the cause with a clinician before starting supplements.",
  },
  wbc_count: {
    category: "clinical_marker",
    plainSummary: "White blood cells fight infection; the count also rises with smoking, stress and inflammation.",
    normalContext: "Roughly 4–11 ×10³ cells/µL.",
    actionableTip: "Recent illness, smoking and stress can raise it; recheck when you are well and discuss persistent changes.",
  },
  platelet_count: {
    category: "clinical_marker",
    plainSummary: "Platelets help blood clot. Very low or high counts can have many causes.",
    normalContext: "Roughly 150–450 ×10³/µL.",
    actionableTip: "Discuss persistently low or high counts with a clinician.",
  },
  rdw: {
    category: "clinical_marker",
    plainSummary: "RDW shows how much red blood cells vary in size; higher values go with nutritional gaps, inflammation and some chronic conditions.",
    normalContext: "Roughly 11.5–14.5%.",
    actionableTip: "A balanced diet matters most; discuss persistently high values with a clinician.",
  },
  serum_albumin: {
    category: "clinical_marker",
    plainSummary: "Albumin is a blood protein made by the liver; lower levels can reflect inflammation, poor nutrition or liver or kidney problems.",
    normalContext: "Roughly 3.5–5.0 g/dL.",
    actionableTip: "Adequate protein in your diet helps; discuss persistently low values with a clinician.",
  },
};

export const GENERAL_TIPS: { id: string; title: string; tip: string }[] = [
  { id: "g-activity", title: "Stay active", tip: "Aim for about 150 minutes of moderate activity a week, such as brisk walking." },
  { id: "g-food", title: "Eat for your heart", tip: "Build meals around vegetables, whole grains, legumes and lean protein, and limit sugary drinks and ultra-processed food." },
  { id: "g-checkups", title: "Keep up regular check-ups", tip: "Have your blood pressure, blood sugar and cholesterol checked regularly, especially as you get older." },
];
