export type TabKey = "workspace" | "api";

export type SpectrumMode = "rgb" | "ir_r" | "ir_l" | "thermal";

export type CameraLayoutMode =
  | "RGB only"
  | "RGB + IR (R)"
  | "RGB + IR (R/L) + Thermal";

export type FeedSourceKind = "webcam" | "sample_lobby" | "sample_courtyard" | "upload";

export interface DetectedPerson {
  trackId: number;
  trackLabel: string;
  box: number[]; // [ymin, xmin, ymax, xmax] 0..1000
  faceBox: number[]; // [ymin, xmin, ymax, xmax] 0..1000 or []
  faceDetected: boolean;
  polygon: Array<[number, number]>; // [y, x] points 0..1000
  status: "known" | "unknown" | "pending";
  matchedName: string;
  matchedBatch: string;
  similarity: number;
  ageEstimate: number | null;
  genderEstimate: string;
  confidence: number;
  summary: string;
}

export interface DetectedAnimal {
  species: string;
  box: number[]; // [ymin, xmin, ymax, xmax] 0..1000
  confidence: number;
}

export interface AnalyzeResponse {
  ok: boolean;
  camera: string;
  sceneSummary: string;
  people: DetectedPerson[];
  animals: DetectedAnimal[];
  arduinoCode: "0" | "1" | "2" | "3";
  arduinoLabel: string;
  analyzedAt: string;
  error?: string;
}

export interface KnownPerson {
  id: string;
  ownerId: string;
  name: string;
  batch: string;
  photoDataUrl: string;
  ageEstimate?: string;
  genderEstimate?: string;
  createdAt?: unknown;
}

export interface SurveillanceEvent {
  id: string;
  ownerId: string;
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
  createdAt?: unknown;
}

export interface SavedCapture {
  id: string;
  ownerId: string;
  camera: string;
  personName: string;
  batch: string;
  status: "known" | "unknown" | "pending";
  ageEstimate: string;
  genderEstimate: string;
  confidence: string;
  bodyDataUrl: string;
  faceDataUrl?: string;
  createdAt?: unknown;
  cutoutDataUrl?: string;
}

export interface SelectedSnapshot {
  camera: string;
  person: DetectedPerson;
  bodyDataUrl: string;
  cutoutDataUrl: string;
  faceDataUrl: string;
  capturedAt: string;
}
