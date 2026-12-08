const isDev = process.env.NODE_ENV === "development";
const isProd = process.env.NODE_ENV === "production";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const rawApiBase = process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE;

if (isProd && !process.env.NEXT_PUBLIC_API_BASE_URL) {
  console.warn(
    "\n[next.config] WARNING: NEXT_PUBLIC_API_BASE_URL is not set for this production build/start. " +
      `The browser bundle will call ${DEFAULT_API_BASE}, which only works when the backend runs on the ` +
      "same machine as the browser. Set NEXT_PUBLIC_API_BASE_URL to the deployed backend origin and rebuild.\n",
  );
}

/** Origin (scheme://host:port) of the backend, used in connect-src. */
function apiOrigin(value) {
  try {
    return new URL(value).origin;
  } catch {
    console.warn(`[next.config] NEXT_PUBLIC_API_BASE_URL is not a valid URL: ${value}`);
    return new URL(DEFAULT_API_BASE).origin;
  }
}

const csp = [
  "default-src 'self'",
  `connect-src 'self' ${apiOrigin(rawApiBase)}${isDev ? " ws: wss:" : ""}`,
  "img-src 'self' data:",
  "font-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  // Next.js App Router emits inline bootstrap/flight scripts, so 'unsafe-inline' is required without a
  // nonce-based setup. The dev server additionally needs 'unsafe-eval' (React Refresh / source maps).
  `script-src 'self' 'unsafe-inline'${isDev ? " 'unsafe-eval'" : ""}`,
  "frame-ancestors 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "object-src 'none'",
].join("; ");

const securityHeaders = [
  { key: "Content-Security-Policy", value: csp },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "no-referrer" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
  { key: "X-Frame-Options", value: "DENY" },
  ...(isProd ? [{ key: "Strict-Transport-Security", value: "max-age=31536000; includeSubDomains" }] : []),
];

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  async headers() {
    return [{ source: "/:path*", headers: securityHeaders }];
  },
};

export default nextConfig;
