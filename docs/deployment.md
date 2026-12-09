# Deploying Hale

| Part | Host | Config in repo |
|---|---|---|
| Website (landing page `/` + workspace `/app`) | **Vercel** | `frontend/vercel.json`, `frontend/.env.example` |
| API (FastAPI, models, SHAP) | **Render** | `render.yaml` (Blueprint) |
| Saved history | **Neon** PostgreSQL | `DATABASE_URL` |

The API cannot run on Vercel. Its dependencies (scikit-learn, XGBoost, SHAP, pandas) exceed the size limit for Vercel serverless functions, and the models are loaded once at startup, which suits a long-running server.

Deploy in this order: **Neon → Render → Vercel → back to Render for CORS.** The API needs to know the website's URL (CORS), and the website needs the API's URL at build time.

## 1. Neon (database)

1. Create a project at neon.tech and copy the **pooled** connection string. It looks like `postgresql://…@ep-…-pooler.<region>.aws.neon.tech/neondb?sslmode=require`.
2. Tables are created automatically on the API's first start (`create_v2_tables`).

## 2. Render (API)

1. Render dashboard → **New → Blueprint** → connect the GitHub repository. Render reads `render.yaml` and proposes the `hale-api` web service.
2. Fill in the two secret variables:
   - `DATABASE_URL`: the Neon string from step 1.
   - `CORS_ORIGINS`: leave as `http://localhost:3000` for now; it gets updated in step 4.
3. Deploy. The build installs `backend/requirements.txt` on Python 3.12.5. The health check is `/v2/health`, which returns 503 if the models fail to load, so a broken build never goes live.
4. Note the service URL, e.g. `https://hale-api.onrender.com`.
5. Check it: `https://hale-api.onrender.com/v2/health` should return `{"status":"ok", …}`. The interactive docs are switched off because `APP_ENV=production`.

What the blueprint configures:

- **Start command:**
  ```
  uvicorn backend.api.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips "*"
  ```
  The proxy flags make the predict rate limit (30 per minute per visitor) see the real visitor address instead of Render's proxy.
- **Memory:** about 320 MB resident with all six models and explainers loaded, so it fits the 512 MB free plan with one worker. Thread pools are capped at 1 to suit a single CPU.
- **Free-plan sleep:** the service sleeps after about 15 minutes idle, and the first request then takes about a minute.
  - The landing page sends a background wake-up request (`ApiWarmup` → `GET /health`) as soon as it loads, so the API is usually awake by the time a visitor opens the workspace.
  - For a live demo, open the site a minute early, or switch the plan to `starter` (always on).

## 3. Vercel (website)

1. Vercel → **Add New → Project** → import the repository.
2. Set **Root Directory** to `frontend`. Vercel detects Next.js. `vercel.json` pins the framework and uses `npm ci`. Node ≥ 20.9 is required, as declared in `package.json` engines.
3. Under **Environment Variables**, for Production (and Preview if wanted):

   | Name | Value |
   |---|---|
   | `NEXT_PUBLIC_API_BASE_URL` | `https://hale-api.onrender.com` (no trailing slash) |
   | `NEXT_PUBLIC_SITE_URL` | `https://<your-project>.vercel.app` (or your custom domain) |

   These are built into the bundle when the site is built. The API origin is also written into the Content-Security-Policy `connect-src`, so **redeploy after changing them**.
4. Deploy and note the URL.

## 4. Connect the two

1. In Render → `hale-api` → Environment, set `CORS_ORIGINS` to the Vercel URL, e.g. `https://hale.vercel.app`. Add a custom domain too if you use one, comma-separated. Save; Render redeploys.
2. Open the site. The landing page should load, and **Start a screening** should open `/app` with the form.

Preview deployments get their own URLs (`hale-git-branch-….vercel.app`). They can only reach the API if that exact origin is added to `CORS_ORIGINS`. Wildcards are not supported, by design.

## 4b. Keep it awake (GitHub Actions)

Free plans sleep: Render spins the API down after ~15 idle minutes (the next visit waits ~1 min), and Neon suspends the database after 5 idle minutes (the next query waits ~0.5 s). Two workflows in `.github/workflows/` handle this:

| Workflow | Runs | Keeps awake | Why |
| --- | --- | --- | --- |
| `keep-alive.yml` ("Keep API awake") | every 5 min, automatically | Render API (+ checks the website) | `/health` never touches the database, so Neon still sleeps |
| `neon-warmup.yml` ("Warm up for a demo") | manually, for 10–240 min | Render API **and** Neon | Run it ~5 min before a demo or evaluation |

Neon is deliberately **not** kept awake 24/7: Free includes 100 CU-hours/project/month (~400 h at 0.25 CU), so a constant ping would exhaust it mid-month and Neon would suspend the database until the next month. A cold database costs only ~0.5 s on the first History save; predictions never use it. Render: one always-on free service uses ~744 of the 750 free instance hours a month.

Setup in GitHub → repo → Settings → Secrets and variables → Actions:

- **Variables:** `HALE_API_URL` = `https://<service>.onrender.com` (required), `HALE_SITE_URL` = the Vercel URL (optional).
- **Secrets:** `NEON_DATABASE_URL` = the pooled Neon string (only for the demo warm-up).

Scheduled workflows run only from the default branch (`main`), are best-effort (GitHub may delay runs), and pause after 60 days without repo activity; re-enable them in the Actions tab. A failed keep-alive run means the API was unreachable even after retries; GitHub emails you.

## 5. Checklist

- [ ] `https://<api>/v2/health` returns `ok`.
- [ ] Landing page loads; there are no CSP errors in the browser console.
- [ ] `/app`: the form loads, an assessment runs, and the result is saved to History.
- [ ] Smartwatch → Analyse a sample → Apply works. Samples are served from `frontend/public/samples`.
- [ ] `https://<api>/docs` returns 404 (docs are off in production).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Cannot reach the assessment service" | `NEXT_PUBLIC_API_BASE_URL` is missing or wrong (rebuild after fixing it), or the API is still waking up (wait about a minute and retry). |
| Browser console: CORS error | The site's exact origin is not in `CORS_ORIGINS` on Render. |
| Browser console: CSP `connect-src` violation | The site was built with a different API URL; redeploy on Vercel. |
| Render deploy fails its health check | Look for `v2_startup_failed` in the logs (e.g. a model file changed without updating its pinned hash). |
| History says "temporarily unavailable" | `DATABASE_URL` is wrong or Neon is paused; check the Render logs for `v2_history_init_failed`. |
