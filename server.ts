import "dotenv/config";
import express from "express";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === "production";

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { "User-Agent": "aistudio-build" } },
});

interface KnownPersonInput {
  id?: string;
  name: string;
  batch: string;
  photoBase64?: string;
  mimeType?: string;
}

interface DetectedPerson {
  trackId: number;
  trackLabel: string;
  box: number[];
  faceBox: number[];
  faceDetected: boolean;
  polygon: Array<[number, number]>;
  status: "known" | "unknown" | "pending";
  matchedName: string;
  matchedBatch: string;
  similarity: number;
  ageEstimate: number | null;
  genderEstimate: string;
  confidence: number;
  summary: string;
}

interface DetectedAnimal {
  species: string;
  box: number[];
  confidence: number;
}

interface ApiEventRow {
  dateTime: string;
  date: string;
  time: string;
  event: string;
  camera: string;
  personName: string;
  batch: string;
  trackId: string;
  species: string;
  ageEstimate: string;
  genderEstimate: string;
  confidence: string;
  arduinoValue: string;
  savedPath: string;
}

const EVENT_CSV_HEADER = [
  "Date and Time",
  "Date",
  "Time",
  "Event",
  "Camera",
  "Person Name",
  "Batch No.",
  "Track ID",
  "Species",
  "Age Estimate",
  "Gender Estimate",
  "Confidence",
  "Arduino Value",
  "Saved File Path",
];

const apiEventsBuffer: ApiEventRow[] = [];
const MAX_API_EVENTS = 250;

function stripDataUrlPrefix(raw: string): { base64: string; mimeType: string } {
  const trimmed = String(raw || "").trim();
  const match = trimmed.match(/^data:([^;]+);base64,(.+)$/);
  if (match) {
    return { mimeType: match[1], base64: match[2] };
  }
  return { mimeType: "image/jpeg", base64: trimmed };
}

function escapeCsvCell(val: unknown): string {
  const str = String(val ?? "");
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function rowsToCsv(rows: ApiEventRow[]): string {
  const lines = [EVENT_CSV_HEADER.map(escapeCsvCell).join(",")];
  for (const r of rows) {
    lines.push(
      [
        r.dateTime,
        r.date,
        r.time,
        r.event,
        r.camera,
        r.personName,
        r.batch,
        r.trackId,
        r.species,
        r.ageEstimate,
        r.genderEstimate,
        r.confidence,
        r.arduinoValue,
        r.savedPath,
      ]
        .map(escapeCsvCell)
        .join(",")
    );
  }
  return lines.join("\n") + "\n";
}

function clampBox(box: unknown): number[] {
  if (!Array.isArray(box) || box.length !== 4) return [];
  const nums = box.map((v) => Math.max(0, Math.min(1000, Number(v) || 0)));
  if (nums[2] <= nums[0] || nums[3] <= nums[1]) return [];
  return nums;
}

/**
 * Clamp and geometrically sanitize a normalized faceBox [ymin, xmin, ymax, xmax]
 * against its parent personBox so faces never spill outside bodies or span shoulders.
 */
function sanitizeFaceBox(rawFaceBox: number[], personBox: number[]): number[] {
  if (rawFaceBox.length !== 4 || personBox.length !== 4) return [];
  const [py1, px1, py2, px2] = personBox;
  const pH = py2 - py1;
  const pW = px2 - px1;
  if (pH <= 0 || pW <= 0) return [];

  // Clamp face strictly inside the parent body box
  let y1 = Math.max(py1, Math.min(py2, rawFaceBox[0]));
  let x1 = Math.max(px1, Math.min(px2, rawFaceBox[1]));
  let y2 = Math.max(py1, Math.min(py2, rawFaceBox[2]));
  let x2 = Math.max(px1, Math.min(px2, rawFaceBox[3]));

  let fh = y2 - y1;
  let fw = x2 - x1;
  if (fh < 10 || fw < 8) return [];

  // On 4:3 frames, normalize aspect ratio (pixel width/height ~= (fw * 4) / (fh * 3))
  const pxAspect = (fw * 4) / (fh * 3);
  if (pxAspect > 1.45) {
    // Box accidentally grabbed shoulders/background laterally — trim symmetrically around center
    const targetW = (fh * 3 * 1.15) / 4;
    const cx = (x1 + x2) / 2;
    x1 = Math.max(px1, cx - targetW / 2);
    x2 = Math.min(px2, cx + targetW / 2);
    fw = x2 - x1;
  } else if (pxAspect < 0.42) {
    // Box too tall/narrow — trim vertically from bottom (neck/chest drift)
    const targetH = (fw * 4) / (3 * 0.65);
    y2 = Math.min(py2, y1 + targetH);
    fh = y2 - y1;
  }

  // Reject impossible lower-body false positives when person box is full-body tall
  const faceCenterY = (y1 + y2) / 2;
  if (fh < pH * 0.45 && faceCenterY > py1 + pH * 0.62) {
    return [];
  }

  return [Math.round(y1), Math.round(x1), Math.round(y2), Math.round(x2)];
}

function clampPolygon(poly: unknown): Array<[number, number]> {
  if (!Array.isArray(poly)) return [];
  const pts: Array<[number, number]> = [];
  for (const pt of poly) {
    if (Array.isArray(pt) && pt.length >= 2) {
      const y = Math.max(0, Math.min(1000, Number(pt[0]) || 0));
      const x = Math.max(0, Math.min(1000, Number(pt[1]) || 0));
      pts.push([y, x]);
    }
  }
  return pts.length >= 3 ? pts : [];
}

function computeArduinoSignal(
  people: DetectedPerson[],
  animals: DetectedAnimal[]
): {
  code: "0" | "1" | "2" | "3";
  label: string;
} {
  const hasKnown = people.some((p) => p.status === "known");
  const hasUnknown = people.some((p) => p.status === "unknown");
  const hasAnimal = animals.length > 0;
  const hasAlert = hasUnknown || hasAnimal;
  if (hasKnown && hasAlert) {
    return { code: "3", label: "VAL:3:BOTH_GREEN_BUZZER_5S" };
  }
  if (hasAlert) {
    return {
      code: "2",
      label: hasUnknown ? "VAL:2:UNKNOWN_BUZZER_5S" : "VAL:2:ANIMAL_BUZZER_5S",
    };
  }
  if (hasKnown) {
    return { code: "1", label: "VAL:1:KNOWN_GREEN_ON" };
  }
  return { code: "0", label: "VAL:0:CLEAR" };
}

function formatNowParts() {
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
  const time = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  return { date, time, dateTime: `${date} ${time}` };
}

async function createServer() {
  const app = express();
  app.set("trust proxy", 1);
  app.use(express.json({ limit: "18mb" }));

  app.use("/api", (req, res, next) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type,Authorization");
    if (req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
  });

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      service: "Sentinel 3D Cloud Vision & Surveillance API",
      mode: "cloud-zero-install",
      visionConfigured: Boolean(process.env.GEMINI_API_KEY),
      timestamp: new Date().toISOString(),
    });
  });

  app.get("/api/openapi.json", (req, res) => {
    const origin =
      process.env.APP_URL && process.env.APP_URL !== "MY_APP_URL"
        ? process.env.APP_URL
        : `${req.protocol}://${req.get("host")}`;
    res.json({
      openapi: "3.1.0",
      info: {
        title: "Sentinel 3D Cloud Surveillance API",
        version: "1.1.0",
        description:
          "High-accuracy zero-install cloud vision detection, polygon segmentation, two-pass facial verification, age/gender estimation, and CSV event export API.",
      },
      servers: [{ url: origin }],
      paths: {
        "/api/health": { get: { summary: "Service health check" } },
        "/api/analyze": {
          post: {
            summary:
              "High-accuracy detection, polygon segmentation, facial matching, age/gender estimation, and hardware alert signal",
          },
        },
        "/api/verify-faces": {
          post: {
            summary:
              "High-resolution second-pass facial crop verification against enrolled reference portraits",
          },
        },
        "/api/enroll-check": {
          post: {
            summary: "Validate a reference portrait image before enrolling in the Known People registry",
          },
        },
        "/api/events": {
          get: { summary: "Read recent API-logged surveillance events" },
          post: { summary: "Append an external surveillance event row" },
        },
        "/api/events/csv": {
          get: { summary: "Download API surveillance event buffer as CSV" },
          post: { summary: "Convert event rows JSON array into sentinel_events.csv" },
        },
      },
    });
  });

  app.post("/api/enroll-check", async (req, res) => {
    try {
      if (!process.env.GEMINI_API_KEY) {
        res.status(503).json({ ok: false, error: "Cloud Vision API key not configured." });
        return;
      }

      const rawImage = String(req.body?.imageBase64 || "");
      if (!rawImage) {
        res.status(400).json({ ok: false, error: "imageBase64 is required." });
        return;
      }
      const { base64, mimeType } = stripDataUrlPrefix(rawImage);

      const interaction = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction:
          "You inspect reference portrait photos for an access-control face database. Verify if a clear human face is visible, return its tight bounding box in [ymin, xmin, ymax, xmax] normalized 0-1000 coordinates, and estimate age and gender accurately.",
        input: [
          { type: "image", mime_type: req.body?.mimeType || mimeType, data: base64 },
          {
            type: "text",
            text: "Check whether a clear human face is present for enrollment and return structured JSON.",
          },
        ],
        generation_config: { thinking_level: "low" },
        store: false,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: {
            type: "object",
            properties: {
              faceDetected: { type: "boolean" },
              qualityNote: { type: "string" },
              faceBox: { type: "array", items: { type: "number" } },
              ageEstimate: { type: "number" },
              genderEstimate: { type: "string" },
            },
            required: ["faceDetected", "qualityNote", "faceBox", "ageEstimate", "genderEstimate"],
          },
        },
      });

      const parsed = JSON.parse(interaction.output_text || "{}");
      res.json({
        ok: true,
        faceDetected: Boolean(parsed.faceDetected),
        qualityNote: String(parsed.qualityNote || ""),
        faceBox: clampBox(parsed.faceBox),
        ageEstimate: parsed.ageEstimate ? Math.round(Number(parsed.ageEstimate)) : null,
        genderEstimate: String(parsed.genderEstimate || "Unknown"),
      });
    } catch (error) {
      console.error("Error in /api/enroll-check:", error);
      res.status(500).json({
        ok: false,
        error: error instanceof Error ? error.message : "Failed to inspect reference image.",
      });
    }
  });

  // High-resolution face crop verification pass for high-accuracy identity matching
  app.post("/api/verify-faces", async (req, res) => {
    try {
      if (!process.env.GEMINI_API_KEY) {
        res.status(503).json({ ok: false, error: "Cloud Vision API key not configured." });
        return;
      }

      const faceCrops: Array<{ trackIndex: number; imageBase64: string }> = Array.isArray(
        req.body?.faceCrops
      )
        ? req.body.faceCrops.slice(0, 6)
        : [];
      const knownPeople: KnownPersonInput[] = Array.isArray(req.body?.knownPeople)
        ? req.body.knownPeople.slice(0, 12)
        : [];
      const matchThreshold = Math.max(
        0.2,
        Math.min(0.95, Number(req.body?.matchThreshold ?? 0.42))
      );

      if (faceCrops.length === 0) {
        res.json({ ok: true, results: [] });
        return;
      }

      const inputBlocks: Array<
        | { type: "image"; mime_type: string; data: string }
        | { type: "text"; text: string }
      > = [];

      const refs = knownPeople.filter((p) => p.photoBase64 && p.name && p.batch);
      if (refs.length > 0) {
        inputBlocks.push({
          type: "text",
          text: "ENROLLED REFERENCE PORTRAITS (match strictly by facial geometry: eye spacing, nose bridge, brow shape, jawline, cheekbones, hairline):",
        });
        refs.forEach((r, idx) => {
          const refImg = stripDataUrlPrefix(r.photoBase64 || "");
          inputBlocks.push({
            type: "text",
            text: `Reference #${idx + 1}: Name="${r.name}", Batch="${r.batch}"`,
          });
          inputBlocks.push({
            type: "image",
            mime_type: r.mimeType || refImg.mimeType,
            data: refImg.base64,
          });
        });
      }

      inputBlocks.push({
        type: "text",
        text: `HIGH-RESOLUTION PROBE HEAD/FACE CROPS TO REFINE & VERIFY (return one object per probe in exact order).
For EVERY probe crop:
1. Return refinedFaceBox [ymin, xmin, ymax, xmax] (0..1000 integers relative to THAT probe crop image):
   - ymin = top of forehead / hairline (exclude ceiling/wall background)
   - ymax = bottom edge of chin (exclude neck/collar/chest)
   - xmin / xmax = outer edges of cheekbones / ears (exclude shoulders/background)
   If no clear face is visible inside the crop, return refinedFaceBox: [].
2. Estimate precise ageEstimate (integer) and genderEstimate ('Male' or 'Female').
3. ${
          refs.length > 0
            ? `Only set isMatch=true if the facial features genuinely belong to the same person as a Reference portrait and similarity >= ${matchThreshold.toFixed(
                2
              )}. Do NOT false-match strangers of the same gender or clothing.`
            : "No reference individuals are enrolled; set isMatch=false, matchedName='', matchedBatch='', similarity=0."
        }`,
      });

      faceCrops.forEach((fc) => {
        const probeImg = stripDataUrlPrefix(fc.imageBase64);
        inputBlocks.push({ type: "text", text: `Probe Track Index ${fc.trackIndex}:` });
        inputBlocks.push({
          type: "image",
          mime_type: probeImg.mimeType,
          data: probeImg.base64,
        });
      });

      const interaction = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction:
          "You are a forensic facial localization and verification specialist. For each probe head crop, output an exact hairline-to-chin, ear-to-ear refinedFaceBox in 0-1000 normalized coordinates relative to the probe crop image, plus accurate age/gender and conservative identity matching.",
        input: inputBlocks,
        generation_config: { thinking_level: "low" },
        store: false,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: {
            type: "object",
            properties: {
              results: {
                type: "array",
                items: {
                  type: "object",
                  properties: {
                    trackIndex: { type: "number" },
                    refinedFaceBox: { type: "array", items: { type: "number" } },
                    isMatch: { type: "boolean" },
                    matchedName: { type: "string" },
                    matchedBatch: { type: "string" },
                    similarity: { type: "number" },
                    ageEstimate: { type: "number" },
                    genderEstimate: { type: "string" },
                  },
                  required: [
                    "trackIndex",
                    "refinedFaceBox",
                    "isMatch",
                    "matchedName",
                    "matchedBatch",
                    "similarity",
                    "ageEstimate",
                    "genderEstimate",
                  ],
                },
              },
            },
            required: ["results"],
          },
        },
      });

      const parsed = JSON.parse(interaction.output_text || "{}") as {
        results?: Array<Record<string, unknown>>;
      };
      const rawResults = Array.isArray(parsed.results) ? parsed.results : [];
      const results = rawResults.map((r) => {
        const sim = Math.max(0, Math.min(1, Number(r.similarity) || 0));
        const matched =
          refs.length > 0 &&
          Boolean(r.isMatch) &&
          sim >= matchThreshold &&
          String(r.matchedName || "").trim().length > 0;
        const refinedFaceBox = clampBox(r.refinedFaceBox);
        return {
          trackIndex: Number(r.trackIndex) || 0,
          refinedFaceBox,
          isMatch: matched,
          matchedName: matched ? String(r.matchedName).trim() : "",
          matchedBatch: matched ? String(r.matchedBatch || "").trim() : "",
          similarity: sim,
          ageEstimate: Math.max(1, Math.min(99, Math.round(Number(r.ageEstimate) || 28))),
          genderEstimate: (() => {
            const g = String(r.genderEstimate || "Unknown").trim().toLowerCase();
            if (g === "male" || g === "m" || g === "man") return "Male";
            if (g === "female" || g === "f" || g === "woman") return "Female";
            return g ? g.charAt(0).toUpperCase() + g.slice(1) : "Unknown";
          })(),
        };
      });

      res.json({ ok: true, results });
    } catch (error) {
      console.error("Error in /api/verify-faces:", error);
      res.status(500).json({
        ok: false,
        error: error instanceof Error ? error.message : "Face verification pass failed.",
      });
    }
  });

  app.post("/api/analyze", async (req, res) => {
    try {
      if (!process.env.GEMINI_API_KEY) {
        res.status(503).json({
          ok: false,
          error: "Cloud Vision API key is not configured on the server.",
        });
        return;
      }

      const rawImage = String(req.body?.imageBase64 || "");
      if (!rawImage) {
        res.status(400).json({ ok: false, error: "imageBase64 is required." });
        return;
      }

      const camera = String(req.body?.camera || "rgb").toUpperCase();
      const detectAnimals = req.body?.detectAnimals !== false;
      const confidenceThreshold = Math.max(
        0.1,
        Math.min(0.95, Number(req.body?.confidenceThreshold ?? 0.4))
      );
      const matchThreshold = Math.max(
        0.2,
        Math.min(0.95, Number(req.body?.matchThreshold ?? 0.42))
      );
      const knownPeople: KnownPersonInput[] = Array.isArray(req.body?.knownPeople)
        ? req.body.knownPeople.slice(0, 10)
        : [];
      const logToApiBuffer = Boolean(req.body?.logToApiBuffer);

      const targetImage = stripDataUrlPrefix(rawImage);

      const inputBlocks: Array<
        | { type: "image"; mime_type: string; data: string }
        | { type: "text"; text: string }
      > = [];

      const enrolledWithPhotos = knownPeople.filter((p) => p.photoBase64 && p.name && p.batch);
      if (enrolledWithPhotos.length > 0) {
        inputBlocks.push({
          type: "text",
          text: "REFERENCE REGISTRY OF KNOWN INDIVIDUALS (compare facial geometry carefully against the final live frame):",
        });
        enrolledWithPhotos.forEach((person, idx) => {
          const refImg = stripDataUrlPrefix(person.photoBase64 || "");
          inputBlocks.push({
            type: "text",
            text: `Reference #${idx + 1}: Name="${person.name}", Batch="${person.batch}"`,
          });
          inputBlocks.push({
            type: "image",
            mime_type: person.mimeType || refImg.mimeType,
            data: refImg.base64,
          });
        });
      }

      inputBlocks.push({
        type: "text",
        text: `LIVE SURVEILLANCE FRAME FROM ${camera} CAMERA.
1. Detect every visible human with:
   - tight body bounding box [ymin, xmin, ymax, xmax] (0..1000 integers)
   - body silhouette polygon: 10 to 16 [y, x] points (0..1000) closely tracing the person's head, shoulders, arms, torso, and legs
   - faceDetected (boolean) and razor-tight faceBox [ymin, xmin, ymax, xmax] (0..1000 integers) framing ONLY the face:
     * ymin = top of forehead / hairline (exclude background/ceiling above head)
     * ymax = bottom edge of chin (exclude neck, collar, and chest)
     * xmin, xmax = outer edges of cheekbones / ears (exclude shoulders and hair flaring wide)
     If face is back-turned or occluded, set faceDetected=false and faceBox=[].
   - ageEstimate (integer) and genderEstimate ('Male' or 'Female')
   - confidence (0..1) >= ${confidenceThreshold.toFixed(2)}
2. ${
          enrolledWithPhotos.length > 0
            ? `Face recognition: compare each detected face strictly against the Reference portraits. Only set status='known', matchedName, matchedBatch, and similarity >= ${matchThreshold.toFixed(
                2
              )} when facial structure genuinely matches. Otherwise set status='unknown' and similarity < ${matchThreshold.toFixed(
                2
              )}.`
            : "No reference individuals are enrolled; set status='unknown' for all humans."
        }
3. ${
          detectAnimals
            ? "Detect any visible animals (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe) with tight box [ymin, xmin, ymax, xmax] and confidence."
            : "Do not detect animals (return animals: [])."
        }`,
      });
      inputBlocks.push({
        type: "image",
        mime_type: req.body?.mimeType || targetImage.mimeType,
        data: targetImage.base64,
      });

      const interaction = await ai.interactions.create({
        model: "gemini-3.5-flash-lite",
        system_instruction:
          "You are Sentinel 3D High-Accuracy Cloud Vision. Produce exact tight normalized [ymin, xmin, ymax, xmax] bounding boxes (0-1000), anatomical silhouette polygons, accurate face boxes, conservative facial identity matching, and accurate age/gender estimates. Never hallucinate subjects or merge two distinct people into one box.",
        input: inputBlocks,
        generation_config: { thinking_level: "minimal" },
        store: false,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: {
            type: "object",
            properties: {
              sceneSummary: { type: "string" },
              people: {
                type: "array",
                items: {
                  type: "object",
                  properties: {
                    trackLabel: { type: "string" },
                    box: { type: "array", items: { type: "number" } },
                    faceBox: { type: "array", items: { type: "number" } },
                    faceDetected: { type: "boolean" },
                    polygon: {
                      type: "array",
                      items: {
                        type: "array",
                        items: { type: "number" },
                      },
                    },
                    status: { type: "string", enum: ["known", "unknown"] },
                    matchedName: { type: "string" },
                    matchedBatch: { type: "string" },
                    similarity: { type: "number" },
                    ageEstimate: { type: "number" },
                    genderEstimate: { type: "string" },
                    confidence: { type: "number" },
                    summary: { type: "string" },
                  },
                  required: [
                    "trackLabel",
                    "box",
                    "faceBox",
                    "faceDetected",
                    "polygon",
                    "status",
                    "matchedName",
                    "matchedBatch",
                    "similarity",
                    "ageEstimate",
                    "genderEstimate",
                    "confidence",
                    "summary",
                  ],
                },
              },
              animals: {
                type: "array",
                items: {
                  type: "object",
                  properties: {
                    species: { type: "string" },
                    box: { type: "array", items: { type: "number" } },
                    confidence: { type: "number" },
                  },
                  required: ["species", "box", "confidence"],
                },
              },
            },
            required: ["sceneSummary", "people", "animals"],
          },
        },
      });

      const raw = JSON.parse(interaction.output_text || "{}") as {
        sceneSummary?: unknown;
        people?: Array<Record<string, unknown>>;
        animals?: Array<Record<string, unknown>>;
      };

      const rawPeople = Array.isArray(raw.people) ? raw.people : [];
      const people: DetectedPerson[] = rawPeople
        .map((p, index): DetectedPerson | null => {
          const box = clampBox(p.box);
          if (box.length !== 4) return null;
          const conf = Math.max(0, Math.min(1, Number(p.confidence) || 0.85));
          if (conf < confidenceThreshold) return null;
          const faceBox = sanitizeFaceBox(clampBox(p.faceBox), box);
          const sim = Math.max(0, Math.min(1, Number(p.similarity) || 0));
          const isKnown =
            p.status === "known" &&
            sim >= matchThreshold &&
            String(p.matchedName || "").trim().length > 0;
          return {
            trackId: index + 1,
            trackLabel: String(p.trackLabel || `${index + 1}`),
            box,
            faceBox,
            faceDetected: Boolean(p.faceDetected) && faceBox.length === 4,
            polygon: clampPolygon(p.polygon),
            status: isKnown ? "known" : "unknown",
            matchedName: isKnown ? String(p.matchedName).trim() : "",
            matchedBatch: isKnown ? String(p.matchedBatch || "").trim() : "",
            similarity: isKnown ? sim : 0,
            ageEstimate: p.ageEstimate
              ? Math.max(1, Math.min(99, Math.round(Number(p.ageEstimate))))
              : null,
            genderEstimate: (() => {
              const g = String(p.genderEstimate || "Unknown").trim().toLowerCase();
              if (g === "male" || g === "m" || g === "man") return "Male";
              if (g === "female" || g === "f" || g === "woman") return "Female";
              return g ? g.charAt(0).toUpperCase() + g.slice(1) : "Unknown";
            })(),
            confidence: conf,
            summary: String(p.summary || ""),
          };
        })
        .filter((item): item is DetectedPerson => item !== null);

      const rawAnimals = Array.isArray(raw.animals) ? raw.animals : [];
      const animals: DetectedAnimal[] = detectAnimals
        ? rawAnimals
            .map((a): DetectedAnimal | null => {
              const box = clampBox(a.box);
              if (box.length !== 4) return null;
              const conf = Math.max(0, Math.min(1, Number(a.confidence) || 0.82));
              if (conf < confidenceThreshold) return null;
              return {
                species: String(a.species || "animal").toLowerCase(),
                box,
                confidence: conf,
              };
            })
            .filter((item): item is DetectedAnimal => item !== null)
        : [];

      const arduino = computeArduinoSignal(people, animals);

      if (logToApiBuffer) {
        const { date, time, dateTime } = formatNowParts();
        for (let i = 0; i < people.length; i += 1) {
          const p = people[i];
          apiEventsBuffer.unshift({
            dateTime,
            date,
            time,
            event: p.status === "known" ? "Known person detected" : "Unknown person detected",
            camera,
            personName: p.status === "known" ? p.matchedName : "Unknown Person",
            batch: p.matchedBatch,
            trackId: String(p.trackId),
            species: "",
            ageEstimate: p.ageEstimate !== null ? String(p.ageEstimate) : "",
            genderEstimate: p.genderEstimate,
            confidence: p.confidence.toFixed(3),
            arduinoValue: arduino.label,
            savedPath: "",
          });
        }
        for (const a of animals) {
          apiEventsBuffer.unshift({
            dateTime,
            date,
            time,
            event: "Animal detected",
            camera,
            personName: "",
            batch: "",
            trackId: "",
            species: a.species,
            ageEstimate: "",
            genderEstimate: "",
            confidence: a.confidence.toFixed(3),
            arduinoValue: arduino.label,
            savedPath: "",
          });
        }
        if (apiEventsBuffer.length > MAX_API_EVENTS) {
          apiEventsBuffer.length = MAX_API_EVENTS;
        }
      }

      res.json({
        ok: true,
        camera,
        sceneSummary: String(raw.sceneSummary || ""),
        people,
        animals,
        arduinoCode: arduino.code,
        arduinoLabel: arduino.label,
        analyzedAt: new Date().toISOString(),
      });
    } catch (error) {
      console.error("Error in /api/analyze:", error);
      res.status(500).json({
        ok: false,
        error: error instanceof Error ? error.message : "Cloud vision analysis failed.",
      });
    }
  });

  app.get("/api/events", (req, res) => {
    const limit = Math.max(1, Math.min(250, Number(req.query.limit || 50)));
    res.json({ ok: true, events: apiEventsBuffer.slice(0, limit) });
  });

  app.post("/api/events", (req, res) => {
    const { date, time, dateTime } = formatNowParts();
    const row: ApiEventRow = {
      dateTime: String(req.body?.dateTime || dateTime),
      date: String(req.body?.date || date),
      time: String(req.body?.time || time),
      event: String(req.body?.event || "External alert"),
      camera: String(req.body?.camera || "API"),
      personName: String(req.body?.personName || ""),
      batch: String(req.body?.batch || ""),
      trackId: String(req.body?.trackId || ""),
      species: String(req.body?.species || ""),
      ageEstimate: String(req.body?.ageEstimate || ""),
      genderEstimate: String(req.body?.genderEstimate || ""),
      confidence: String(req.body?.confidence || ""),
      arduinoValue: String(req.body?.arduinoValue || "VAL:0:CLEAR"),
      savedPath: String(req.body?.savedPath || ""),
    };
    apiEventsBuffer.unshift(row);
    if (apiEventsBuffer.length > MAX_API_EVENTS) {
      apiEventsBuffer.length = MAX_API_EVENTS;
    }
    res.status(201).json({ ok: true, event: row });
  });

  app.get("/api/events/csv", (_req, res) => {
    const csvText = rowsToCsv(apiEventsBuffer);
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="sentinel_events.csv"');
    res.send(csvText);
  });

  app.post("/api/events/csv", (req, res) => {
    const rows: ApiEventRow[] = Array.isArray(req.body?.events) ? req.body.events : apiEventsBuffer;
    const csvText = rowsToCsv(rows);
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="sentinel_events.csv"');
    res.send(csvText);
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      const indexFile = path.join(distDir, "index.html");
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send("Build output not found.");
      }
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Sentinel 3D Cloud listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
