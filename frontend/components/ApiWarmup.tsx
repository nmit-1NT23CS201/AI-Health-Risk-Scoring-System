"use client";

import { useEffect } from "react";
import { warmUpApi } from "@/lib/api";

/** Renders nothing; on mount, pings the API so a sleeping backend is awake by the time the workspace opens. */
export default function ApiWarmup() {
  useEffect(() => {
    warmUpApi();
  }, []);
  return null;
}
