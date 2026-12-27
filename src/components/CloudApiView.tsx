import React, { useState } from "react";
import { Check, Copy, Play, Terminal } from "lucide-react";

export const CloudApiView: React.FC = () => {
  const origin = typeof window !== "undefined" ? window.location.origin : "";
  const [copiedId, setCopiedId] = useState<string>("");
  const [testing, setTesting] = useState(false);
  const [apiOutput, setApiOutput] = useState<string>("");

  const copyText = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(""), 1800);
  };

  const runHealthTest = async () => {
    setTesting(true);
    try {
      const res = await fetch("/api/health");
      const json = await res.json();
      setApiOutput(JSON.stringify(json, null, 2));
    } catch (err) {
      setApiOutput(JSON.stringify({ error: String(err) }, null, 2));
    } finally {
      setTesting(false);
    }
  };

  const runSampleAnalyze = async () => {
    setTesting(true);
    try {
      const imgResp = await fetch("/src/assets/images/sample_lobby_feed_1797523508171.jpg");
      const blob = await imgResp.blob();
      const base64 = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(String(reader.result || ""));
        reader.readAsDataURL(blob);
      });

      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          imageBase64: base64,
          camera: "rgb",
          detectAnimals: true,
          confidenceThreshold: 0.4,
          logToApiBuffer: true,
        }),
      });
      const json = await res.json();
      setApiOutput(JSON.stringify(json, null, 2));
    } catch (err) {
      setApiOutput(JSON.stringify({ error: String(err) }, null, 2));
    } finally {
      setTesting(false);
    }
  };

  const curlAnalyze = `curl -X POST "${origin}/api/analyze" \\
  -H "Content-Type: application/json" \\
  -d '{
    "imageBase64": "<BASE64_JPEG_OR_PNG>",
    "camera": "rgb",
    "detectAnimals": true,
    "confidenceThreshold": 0.4,
    "logToApiBuffer": true
  }'`;

  const fetchExample = `const response = await fetch("${origin}/api/analyze", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    imageBase64: frameDataUrl,
    camera: "rgb",
    detectAnimals: true,
    knownPeople: [
      { name: "Elena Rostova", batch: "SEC-204", photoBase64: refDataUrl }
    ]
  })
});
const result = await response.json();`;

  const endpoints = [
    { method: "GET", path: "/api/health", desc: "Cloud engine health check and vision readiness" },
    { method: "POST", path: "/api/analyze", desc: "Detect humans, animals, known matches, age/gender, and hardware state" },
    { method: "POST", path: "/api/enroll-check", desc: "Validate face visibility and attributes in a portrait image" },
    { method: "GET", path: "/api/events", desc: "Retrieve recent API-logged detection events" },
    { method: "GET", path: "/api/events/csv", desc: "Download sentinel_events.csv from cloud API buffer" },
    { method: "GET", path: "/api/openapi.json", desc: "OpenAPI 3.1 machine-readable schema" },
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left 7 cols: Endpoint Reference & Code Snippets */}
      <div className="lg:col-span-7 space-y-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-white">Cloud REST API Reference</h2>
            <p className="text-xs text-slate-400">
              Accessible from any device, edge camera, or script with zero local installation. Base URL:{" "}
              <span className="font-mono text-sky-400">{origin}</span>
            </p>
          </div>

          <div className="divide-y divide-slate-800 border border-slate-800 rounded-lg overflow-hidden">
            {endpoints.map((ep) => (
              <div
                key={ep.path}
                className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-3 bg-slate-950/60"
              >
                <div className="flex items-center gap-3">
                  <span
                    className={`font-mono text-xs font-semibold w-12 ${
                      ep.method === "POST" ? "text-amber-400" : "text-emerald-400"
                    }`}
                  >
                    {ep.method}
                  </span>
                  <span className="font-mono text-xs text-slate-100">{ep.path}</span>
                </div>
                <span className="text-xs text-slate-400">{ep.desc}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">cURL Request Example</h3>
            <button
              type="button"
              onClick={() => void copyText("curl", curlAnalyze)}
              className="inline-flex items-center gap-1.5 text-xs text-slate-300 hover:text-white"
            >
              {copiedId === "curl" ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedId === "curl" ? "Copied" : "Copy"}
            </button>
          </div>
          <pre className="p-4 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed">
            {curlAnalyze}
          </pre>

          <div className="flex items-center justify-between pt-2">
            <h3 className="text-sm font-semibold text-white">Browser / Node Fetch Example</h3>
            <button
              type="button"
              onClick={() => void copyText("fetch", fetchExample)}
              className="inline-flex items-center gap-1.5 text-xs text-slate-300 hover:text-white"
            >
              {copiedId === "fetch" ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedId === "fetch" ? "Copied" : "Copy"}
            </button>
          </div>
          <pre className="p-4 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed">
            {fetchExample}
          </pre>
        </div>
      </div>

      {/* Right 5 cols: Live API Playground */}
      <div className="lg:col-span-5 bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-sky-400" />
          <h3 className="text-sm font-semibold text-white">Live API Tester</h3>
        </div>
        <p className="text-xs text-slate-400 leading-relaxed">
          Invoke the live cloud endpoints directly from this panel to verify JSON detection payloads and response latency.
        </p>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={testing}
            onClick={() => void runHealthTest()}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold bg-slate-800 hover:bg-slate-700 disabled:opacity-60 text-white rounded-lg transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            Test GET /api/health
          </button>
          <button
            type="button"
            disabled={testing}
            onClick={() => void runSampleAnalyze()}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold bg-sky-600 hover:bg-sky-500 disabled:opacity-60 text-white rounded-lg transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            {testing ? "Calling..." : "Test POST /api/analyze"}
          </button>
        </div>

        <pre className="p-4 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono text-slate-200 overflow-auto max-h-[460px] leading-relaxed">
          {apiOutput || "// Click a test button above to inspect live JSON response"}
        </pre>
      </div>
    </div>
  );
};
