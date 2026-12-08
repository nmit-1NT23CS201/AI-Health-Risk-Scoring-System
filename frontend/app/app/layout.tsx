import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Screening workspace",
  description: "Run a Hale screening: cardiovascular disease, diabetes and hypertension estimates with key contributing factors.",
};

export default function AppLayout({ children }: { children: React.ReactNode }) {
  return children;
}
