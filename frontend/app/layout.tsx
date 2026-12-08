import type { Metadata, Viewport } from "next";
import "./globals.css";
import { Inter, JetBrains_Mono } from "next/font/google";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-jetbrains",
});

const TITLE = "Hale — See risk early. Stay hale.";
const DESCRIPTION =
  "Hale estimates the risk of cardiovascular disease, diabetes and hypertension from everyday health information and shows what drives each estimate. Research prototype, not a diagnosis.";

export const metadata: Metadata = {
  // Absolute base for Open Graph URLs; set NEXT_PUBLIC_SITE_URL to the deployed origin (e.g. on Vercel).
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:3000"),
  title: { default: TITLE, template: "%s · Hale" },
  description: DESCRIPTION,
  applicationName: "Hale",
  openGraph: { title: TITLE, description: DESCRIPTION, siteName: "Hale", type: "website" },
};

export const viewport: Viewport = {
  themeColor: "#084c8d",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={`${inter.variable} ${jetbrains.variable}`}>
        {children}
      </body>
    </html>
  );
}
