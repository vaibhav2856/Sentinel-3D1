#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SENTINEL 3D (Cloud Edition) — Single-File Python Surveillance Engine
====================================================================
Matches the Sentinel 3D web app features:
  1. Cloud Vision human & animal detection, age/gender estimation, and
     high-accuracy 2-pass face framing + known-person verification using
     the official `google-genai` SDK (`gemini-3.5-flash-lite`).
  2. Pretrained MediaPipe Selfie Segmentation (landscape) for pixel-accurate
     human silhouettes and transparent RGBA PNG cutouts.
  3. Bright GREEN frames for known people, bright RED frames for unknown
     people, crisp corner brackets, and independent face-reticle tracking.
  4. Configurable camera feed latency ring buffer (`--latency-ms`) synced
     with real-time template tracking so frames glide smoothly as people move.
  5. Exact Arduino USB Serial protocol (`pyserial`, 9600 baud) matching
     `sentinel_arduino.ino`:
       - '0' -> Clear (LED OFF, buzzer OFF, servo returns to 0 deg)
       - '1' -> Known person ONLY (Green LED ON, buzzer OFF, servo UP 90 deg)
       - '2' -> Unknown person OR animal (LED OFF, buzzer 5s, servo stays put)
       - '3' -> Both known AND alert (LED ON, buzzer 5s, servo stays put)
  6. Automatic CSV event logging (`sentinel_3d_data/sentinel_events.csv`).
  7. Click any detected person in the live window to capture their face crop,
     body crop, and transparent segmented PNG; press `s` to save to disk.
  8. Optional voice alerts via `pyttsx3` and optional known-person enrollment.

Install:
  pip install google-genai opencv-python mediapipe numpy pyserial pyttsx3

Set API key (never hardcode keys in source code):
  # Linux / macOS:
  export GEMINI_API_KEY="YOUR_KEY_HERE"
  # Windows PowerShell:
  $env:GEMINI_API_KEY="YOUR_KEY_HERE"

Run:
  python sentinel_3d_cloud.py
  python sentinel_3d_cloud.py --source 0 --latency-ms 800 --arduino-port COM4
  python sentinel_3d_cloud.py --enroll "Aarav Sharma" --batch B-204 --photo face.jpg
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# Optional runtime dependencies (graceful fallback if omitted)
try:
    from google import genai
except ImportError:
    genai = None  # type: ignore

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore

try:
    import serial
except ImportError:
    serial = None  # type: ignore

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None  # type: ignore


# -----------------------------------------------------------------------------
# Paths & Constants
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "sentinel_3d_data"
PEOPLE_DIR = DATA_DIR / "known_people"
PEOPLE_IMAGES_DIR = PEOPLE_DIR / "images"
SAVED_DIR = DATA_DIR / "manually_saved"
LOG_FILE = DATA_DIR / "sentinel_events.csv"
PEOPLE_FILE = PEOPLE_DIR / "people.json"

for _folder in (DATA_DIR, PEOPLE_DIR, PEOPLE_IMAGES_DIR, SAVED_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

FRAME_W, FRAME_H = 800, 600
TRACK_W, TRACK_H = 160, 120
CLOUD_MODEL = "gemini-3.5-flash-lite"

EVENT_HEADER = [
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
]


# -----------------------------------------------------------------------------
# Data Structures & Helpers
# -----------------------------------------------------------------------------
@dataclass
class DetectedPerson:
    track_id: int
    box: list[int]  # [ymin, xmin, ymax, xmax] normalized 0..1000
    face_box: list[int] = field(default_factory=list)
    face_detected: bool = False
    polygon: list[list[int]] = field(default_factory=list)
    status: str = "unknown"  # "known" | "unknown"
    matched_name: str = ""
    matched_batch: str = ""
    similarity: float = 0.0
    age_estimate: Optional[int] = None
    gender_estimate: str = "Unknown"
    confidence: float = 0.85


@dataclass
class DetectedAnimal:
    species: str
    box: list[int]  # [ymin, xmin, ymax, xmax] normalized 0..1000
    confidence: float = 0.8


def safe_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))
    return cleaned.strip("_") or "unknown"


def clamp_box(box: Any) -> list[int]:
    if not isinstance(box, list) or len(box) != 4:
        return []
    vals = [max(0, min(1000, int(round(float(v))))) for v in box]
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return []
    return vals


def sanitize_face_box(raw_face: list[int], person_box: list[int]) -> list[int]:
    """Clamp and geometrically validate faceBox inside parent personBox."""
    if len(raw_face) != 4 or len(person_box) != 4:
        return []
    py1, px1, py2, px2 = person_box
    ph, pw = py2 - py1, px2 - px1
    if ph <= 0 or pw <= 0:
        return []

    y1 = max(py1, min(py2, raw_face[0]))
    x1 = max(px1, min(px2, raw_face[1]))
    y2 = max(py1, min(py2, raw_face[2]))
    x2 = max(px1, min(px2, raw_face[3]))
    fh, fw = y2 - y1, x2 - x1
    if fh < 10 or fw < 8:
        return []

    px_aspect = (fw * 4.0) / (fh * 3.0)
    if px_aspect > 1.45:
        target_w = (fh * 3.0 * 1.15) / 4.0
        cx = (x1 + x2) / 2.0
        x1 = max(px1, cx - target_w / 2.0)
        x2 = min(px2, cx + target_w / 2.0)
        fw = x2 - x1
    elif px_aspect < 0.42:
        target_h = (fw * 4.0) / (3.0 * 0.65)
        y2 = min(py2, y1 + target_h)
        fh = y2 - y1

    if fh < ph * 0.45 and ((y1 + y2) / 2.0) > py1 + ph * 0.62:
        return []
    return [int(round(y1)), int(round(x1)), int(round(y2)), int(round(x2))]


def box_iou(a: list[int], b: list[int]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    y1, x1 = max(a[0], b[0]), max(a[1], b[1])
    y2, x2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y2 - y1) * max(0, x2 - x1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def cover_resize(frame: np.ndarray, dst_w: int = FRAME_W, dst_h: int = FRAME_H) -> np.ndarray:
    """Center-crop cover resize to exact 4:3 so boxes/masks/clicks align 1:1."""
    sh, sw = frame.shape[:2]
    src_aspect = sw / max(1, sh)
    dst_aspect = dst_w / dst_h
    if src_aspect > dst_aspect:
        new_w = int(sh * dst_aspect)
        x0 = (sw - new_w) // 2
        crop = frame[:, x0 : x0 + new_w]
    elif src_aspect < dst_aspect:
        new_h = int(sw / dst_aspect)
        y0 = (sh - new_h) // 2
        crop = frame[y0 : y0 + new_h, :]
    else:
        crop = frame
    return cv2.resize(crop, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)


def compute_arduino_code(people: list[DetectedPerson], animals: list[DetectedAnimal]) -> str:
    has_known = any(p.status == "known" for p in people)
    has_unknown = any(p.status == "unknown" for p in people)
    has_alert = has_unknown or len(animals) > 0
    if has_known and has_alert:
        return "3"
    if has_alert:
        return "2"
    if has_known:
        return "1"
    return "0"


def encode_jpeg_bytes(img: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame.")
    return buf.tobytes()


# -----------------------------------------------------------------------------
# Persistent People Database & Event CSV Logger
# -----------------------------------------------------------------------------
class PeopleDatabase:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []
        if PEOPLE_FILE.exists():
            try:
                raw = json.loads(PEOPLE_FILE.read_text(encoding="utf-8"))
                self.items = [x for x in raw if isinstance(x, dict) and x.get("name") and x.get("photo")]
            except Exception:
                self.items = []

    def save(self) -> None:
        PEOPLE_FILE.write_text(json.dumps(self.items, indent=2), encoding="utf-8")

    def enroll(self, name: str, batch: str, photo_path: Path) -> None:
        if not photo_path.exists():
            raise FileNotFoundError(f"Reference photo not found: {photo_path}")
        dest = PEOPLE_IMAGES_DIR / f"{safe_name(name)}_{safe_name(batch)}_{int(time.time())}.jpg"
        img = cv2.imread(str(photo_path))
        if img is None:
            raise ValueError(f"Could not read image: {photo_path}")
        cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        self.items.append({"name": name.strip(), "batch": batch.strip(), "photo": str(dest)})
        self.save()
        print(f"[DB] Enrolled {name} (Batch: {batch}) -> {dest}")

    def load_references(self, limit: int = 8) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for item in self.items[:limit]:
            p = Path(item["photo"])
            if p.exists():
                refs.append(
                    {
                        "name": item["name"],
                        "batch": item["batch"],
                        "bytes": p.read_bytes(),
                    }
                )
        return refs


class EventLogger:
    def __init__(self, csv_path: Path = LOG_FILE) -> None:
        self.path = csv_path
        self.lock = threading.Lock()
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(EVENT_HEADER)

    def log(
        self,
        event: str,
        camera: str = "RGB",
        person_name: str = "",
        batch: str = "",
        track_id: str = "",
        species: str = "",
        age: str = "",
        gender: str = "",
        confidence: str = "",
        arduino_val: str = "0",
        saved_path: str = "",
    ) -> None:
        now = datetime.now()
        dt = now.strftime("%Y-%m-%d %H:%M:%S")
        row = [
            dt,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            event,
            camera,
            person_name,
            batch,
            track_id,
            species,
            age,
            gender,
            confidence,
            arduino_val,
            saved_path,
        ]
        with self.lock:
            with self.path.open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(row)


# -----------------------------------------------------------------------------
# Arduino USB Serial & Voice Alert Helpers
# -----------------------------------------------------------------------------
class ArduinoLink:
    def __init__(self, port: Optional[str], baud: int = 9600) -> None:
        self.port_name = port
        self.baud = baud
        self.conn = None
        self.last_code = ""
        if port and serial is not None:
            try:
                self.conn = serial.Serial(port, baudrate=baud, timeout=0.2)
                time.sleep(2.0)  # Wait for Arduino auto-reset
                print(f"[ARDUINO] Connected on {port} @ {baud} baud")
            except Exception as exc:
                print(f"[ARDUINO] Could not open {port}: {exc}")
                self.conn = None
        elif port:
            print("[ARDUINO] pyserial not installed; running in simulated mode.")

    def send(self, code: str) -> None:
        if code not in ("0", "1", "2", "3"):
            return
        if self.conn is not None:
            try:
                self.conn.write(f"{code}\n".encode("ascii"))
                self.conn.flush()
            except Exception as exc:
                print(f"[ARDUINO] Serial write failed: {exc}")
                self.conn = None
        if code != self.last_code:
            self.last_code = code
            print(f"[ARDUINO] Sent code '{code}'")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.write(b"0\n")
                self.conn.close()
            except Exception:
                pass


class VoiceAlerter:
    def __init__(self, enabled: bool = True, message: str = "Alert! Unknown person detected.") -> None:
        self.enabled = enabled and pyttsx3 is not None
        self.message = message
        self.last_spoken = 0.0

    def trigger(self) -> None:
        if not self.enabled:
            return
        now = time.time()
        if now - self.last_spoken < 8.0:
            return
        self.last_spoken = now

        def _speak() -> None:
            try:
                engine = pyttsx3.init()
                engine.say(self.message)
                engine.runAndWait()
            except Exception:
                pass

        threading.Thread(target=_speak, daemon=True).start()


# -----------------------------------------------------------------------------
# Cloud Vision 2-Pass Analyzer (google-genai)
# -----------------------------------------------------------------------------
class CloudVisionAnalyzer:
    def __init__(
        self,
        confidence_threshold: float = 0.4,
        match_threshold: float = 0.42,
        detect_animals: bool = True,
        two_pass: bool = True,
    ) -> None:
        if genai is None:
            raise RuntimeError("Missing dependency: pip install google-genai")
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Set the GEMINI_API_KEY environment variable before running.")
        self.client = genai.Client(api_key=api_key)
        self.confidence_threshold = confidence_threshold
        self.match_threshold = match_threshold
        self.detect_animals = detect_animals
        self.two_pass = two_pass

    def _b64(self, data: bytes) -> str:
        return base64.b64encode(data).decode("ascii")

    def analyze_frame(
        self, frame_bgr: np.ndarray, refs: list[dict[str, Any]]
    ) -> tuple[list[DetectedPerson], list[DetectedAnimal]]:
        jpeg = encode_jpeg_bytes(frame_bgr, quality=82)
        inputs: list[dict[str, Any]] = []

        if refs:
            inputs.append(
                {
                    "type": "text",
                    "text": "REFERENCE REGISTRY OF KNOWN INDIVIDUALS (compare facial geometry carefully against the live frame):",
                }
            )
            for idx, r in enumerate(refs, start=1):
                inputs.append(
                    {"type": "text", "text": f'Reference #{idx}: Name="{r["name"]}", Batch="{r["batch"]}"'}
                )
                inputs.append({"type": "image", "mime_type": "image/jpeg", "data": self._b64(r["bytes"])})

        match_rule = (
            f"Only set status='known', matchedName, matchedBatch, and similarity >= {self.match_threshold:.2f} when facial structure genuinely matches a Reference portrait."
            if refs
            else "No reference individuals are enrolled; set status='unknown' for all humans."
        )
        animal_rule = (
            "Detect visible animals (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe)."
            if self.detect_animals
            else "Return animals: []."
        )

        inputs.append(
            {
                "type": "text",
                "text": (
                    "LIVE SURVEILLANCE FRAME.\n"
                    "1. Detect every visible human with:\n"
                    "   - tight box [ymin, xmin, ymax, xmax] (0..1000)\n"
                    "   - razor-tight faceBox [ymin, xmin, ymax, xmax]: hairline/forehead to chin, cheekbone to cheekbone; [] if occluded\n"
                    "   - polygon: 10..16 [y, x] silhouette points\n"
                    f"   - ageEstimate, genderEstimate ('Male' or 'Female'), confidence >= {self.confidence_threshold:.2f}\n"
                    f"2. {match_rule}\n"
                    f"3. {animal_rule}"
                ),
            }
        )
        inputs.append({"type": "image", "mime_type": "image/jpeg", "data": self._b64(jpeg)})

        schema = {
            "type": "object",
            "properties": {
                "people": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "box": {"type": "array", "items": {"type": "number"}},
                            "faceBox": {"type": "array", "items": {"type": "number"}},
                            "faceDetected": {"type": "boolean"},
                            "polygon": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                            },
                            "status": {"type": "string", "enum": ["known", "unknown"]},
                            "matchedName": {"type": "string"},
                            "matchedBatch": {"type": "string"},
                            "similarity": {"type": "number"},
                            "ageEstimate": {"type": "number"},
                            "genderEstimate": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                        "required": [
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
                        ],
                    },
                },
                "animals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "species": {"type": "string"},
                            "box": {"type": "array", "items": {"type": "number"}},
                            "confidence": {"type": "number"},
                        },
                        "required": ["species", "box", "confidence"],
                    },
                },
            },
            "required": ["people", "animals"],
        }

        interaction = self.client.interactions.create(
            model=CLOUD_MODEL,
            system_instruction=(
                "You are Sentinel 3D High-Accuracy Cloud Vision. Return tight normalized [ymin, xmin, ymax, xmax] "
                "bounding boxes (0-1000), hairline-to-chin face boxes, conservative facial identity matching, "
                "and accurate age/gender estimates."
            ),
            input=inputs,
            generation_config={"thinking_level": "minimal"},
            store=False,
            response_format={"type": "text", "mime_type": "application/json", "schema": schema},
        )
        raw = json.loads(interaction.output_text or "{}")

        people: list[DetectedPerson] = []
        for idx, p in enumerate(raw.get("people", []) or [], start=1):
            box = clamp_box(p.get("box"))
            if not box:
                continue
            conf = max(0.0, min(1.0, float(p.get("confidence", 0.85))))
            if conf < self.confidence_threshold:
                continue
            face_box = sanitize_face_box(clamp_box(p.get("faceBox")), box)
            sim = max(0.0, min(1.0, float(p.get("similarity", 0.0))))
            is_known = (
                bool(refs)
                and p.get("status") == "known"
                and sim >= self.match_threshold
                and bool(str(p.get("matchedName", "")).strip())
            )
            poly_pts = []
            for pt in p.get("polygon", []) or []:
                if isinstance(pt, list) and len(pt) >= 2:
                    poly_pts.append([max(0, min(1000, int(pt[0]))), max(0, min(1000, int(pt[1])))])
            gender = str(p.get("genderEstimate", "Unknown")).strip().capitalize()
            age_val = int(round(float(p["ageEstimate"]))) if p.get("ageEstimate") else None
            people.append(
                DetectedPerson(
                    track_id=idx,
                    box=box,
                    face_box=face_box,
                    face_detected=bool(p.get("faceDetected")) and len(face_box) == 4,
                    polygon=poly_pts if len(poly_pts) >= 3 else [],
                    status="known" if is_known else "unknown",
                    matched_name=str(p.get("matchedName", "")).strip() if is_known else "",
                    matched_batch=str(p.get("matchedBatch", "")).strip() if is_known else "",
                    similarity=sim if is_known else 0.0,
                    age_estimate=age_val,
                    gender_estimate=gender,
                    confidence=conf,
                )
            )

        animals: list[DetectedAnimal] = []
        if self.detect_animals:
            for a in raw.get("animals", []) or []:
                box = clamp_box(a.get("box"))
                conf = max(0.0, min(1.0, float(a.get("confidence", 0.8))))
                if box and conf >= self.confidence_threshold:
                    animals.append(
                        DetectedAnimal(species=str(a.get("species", "animal")).lower(), box=box, confidence=conf)
                    )

        # Pass 2: Zoomed-in head crop refinement (exact faceBox + identity check)
        if self.two_pass and people:
            self._refine_faces_pass2(frame_bgr, people, refs)

        return people, animals

    def _refine_faces_pass2(
        self, frame_bgr: np.ndarray, people: list[DetectedPerson], refs: list[dict[str, Any]]
    ) -> None:
        h, w = frame_bgr.shape[:2]
        crops: list[tuple[int, list[float], bytes]] = []
        for idx, p in enumerate(people):
            if len(p.face_box) != 4:
                continue
            fy1, fx1, fy2, fx2 = p.face_box
            py1, px1, py2, px2 = p.box
            rw, rh = ((fx2 - fx1) / 1000.0) * w, ((fy2 - fy1) / 1000.0) * h
            x1 = max(int((px1 / 1000.0) * w - 12), int((fx1 / 1000.0) * w - max(16.0, rw * 0.45)), 0)
            y1 = max(int((py1 / 1000.0) * h - 12), int((fy1 / 1000.0) * h - max(16.0, rh * 0.45)), 0)
            x2 = min(int((px2 / 1000.0) * w + 12), int((fx2 / 1000.0) * w + max(16.0, rw * 0.45)), w)
            y2 = min(int((py2 / 1000.0) * h + 12), int((fy2 / 1000.0) * h + max(14.0, rh * 0.35)), h)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            crop_bytes = encode_jpeg_bytes(frame_bgr[y1:y2, x1:x2], quality=86)
            bounds = [(y1 / h) * 1000.0, (x1 / w) * 1000.0, (y2 / h) * 1000.0, (x2 / w) * 1000.0]
            crops.append((idx, bounds, crop_bytes))

        if not crops:
            return

        inputs: list[dict[str, Any]] = []
        if refs:
            inputs.append({"type": "text", "text": "ENROLLED REFERENCE PORTRAITS:"})
            for i, r in enumerate(refs, start=1):
                inputs.append({"type": "text", "text": f'Ref #{i}: Name="{r["name"]}", Batch="{r["batch"]}"'})
                inputs.append({"type": "image", "mime_type": "image/jpeg", "data": self._b64(r["bytes"])})

        inputs.append(
            {
                "type": "text",
                "text": (
                    "Refine hairline-to-chin, ear-to-ear refinedFaceBox [ymin, xmin, ymax, xmax] (0..1000) "
                    "inside EACH probe crop and verify identity strictly."
                ),
            }
        )
        for idx, _, cbytes in crops:
            inputs.append({"type": "text", "text": f"Probe Track Index {idx}:"})
            inputs.append({"type": "image", "mime_type": "image/jpeg", "data": self._b64(cbytes)})

        schema = {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "trackIndex": {"type": "number"},
                            "refinedFaceBox": {"type": "array", "items": {"type": "number"}},
                            "isMatch": {"type": "boolean"},
                            "matchedName": {"type": "string"},
                            "matchedBatch": {"type": "string"},
                            "similarity": {"type": "number"},
                            "ageEstimate": {"type": "number"},
                            "genderEstimate": {"type": "string"},
                        },
                        "required": [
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
                }
            },
            "required": ["results"],
        }

        try:
            interaction = self.client.interactions.create(
                model=CLOUD_MODEL,
                system_instruction="Forensic facial localization & verification specialist.",
                input=inputs,
                generation_config={"thinking_level": "low"},
                store=False,
                response_format={"type": "text", "mime_type": "application/json", "schema": schema},
            )
            parsed = json.loads(interaction.output_text or "{}")
            bounds_map = {idx: b for idx, b, _ in crops}
            for r in parsed.get("results", []) or []:
                idx = int(r.get("trackIndex", -1))
                if idx < 0 or idx >= len(people) or idx not in bounds_map:
                    continue
                target = people[idx]
                cy1, cx1, cy2, cx2 = bounds_map[idx]
                rf = clamp_box(r.get("refinedFaceBox"))
                if len(rf) == 4:
                    proj = [
                        int(round(cy1 + (rf[0] / 1000.0) * (cy2 - cy1))),
                        int(round(cx1 + (rf[1] / 1000.0) * (cx2 - cx1))),
                        int(round(cy1 + (rf[2] / 1000.0) * (cy2 - cy1))),
                        int(round(cx1 + (rf[3] / 1000.0) * (cx2 - cx1))),
                    ]
                    clean_face = sanitize_face_box(proj, target.box)
                    if clean_face:
                        target.face_box = clean_face
                        target.face_detected = True
                if refs:
                    sim = max(0.0, min(1.0, float(r.get("similarity", 0.0))))
                    matched = bool(r.get("isMatch")) and sim >= self.match_threshold and bool(str(r.get("matchedName", "")).strip())
                    target.status = "known" if matched else "unknown"
                    target.matched_name = str(r.get("matchedName", "")).strip() if matched else ""
                    target.matched_batch = str(r.get("matchedBatch", "")).strip() if matched else ""
                    target.similarity = sim if matched else 0.0
                if r.get("ageEstimate"):
                    target.age_estimate = max(1, min(99, int(round(float(r["ageEstimate"])))))
                g = str(r.get("genderEstimate", "")).strip().capitalize()
                if g in ("Male", "Female"):
                    target.gender_estimate = g
        except Exception as exc:
            print(f"[PASS2] Skipped transient refinement error: {exc}")


# -----------------------------------------------------------------------------
# Pretrained MediaPipe Person Segmenter + Fast Dual-Anchor Motion Tracker
# -----------------------------------------------------------------------------
class MediaPipeSegmenter:
    def __init__(self, enabled: bool = True) -> None:
        self.segmenter = None
        if enabled and mp is not None and hasattr(mp, "solutions"):
            try:
                self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
                print("[MEDIAPIPE] SelfieSegmentation (landscape) ready.")
            except Exception as exc:
                print(f"[MEDIAPIPE] Unavailable ({exc}); falling back to polygon masks.")

    def compute_alpha(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.segmenter is None:
            return None
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.segmenter.process(rgb)
        if res.segmentation_mask is None:
            return None
        prob = res.segmentation_mask
        alpha = np.clip((prob - 0.36) / (0.68 - 0.36), 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)  # smoothstep anti-aliasing
        return (alpha * 255).astype(np.uint8)

    def close(self) -> None:
        if self.segmenter is not None:
            self.segmenter.close()


class MotionTracker:
    """Fast OpenCV template tracker keeping body & face frames moving smoothly between AI scans."""

    def __init__(self) -> None:
        self.templates: dict[int, dict[str, Any]] = {}

    def clear(self) -> None:
        self.templates.clear()

    def seed(self, frame_bgr: np.ndarray, people: list[DetectedPerson]) -> None:
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (TRACK_W, TRACK_H)), cv2.COLOR_BGR2GRAY)
        self.templates.clear()
        for p in people:
            by1, bx1, by2, bx2 = [int((v / 1000.0) * (TRACK_H if i % 2 == 0 else TRACK_W)) for i, v in enumerate(p.box)]
            body_tpl = self._extract(gray, (bx1 + bx2) // 2, int(by1 + (by2 - by1) * 0.42), int((bx2 - bx1) * 0.56), int((by2 - by1) * 0.44), 12, 36)
            face_tpl = None
            if len(p.face_box) == 4:
                fy1, fx1, fy2, fx2 = [int((v / 1000.0) * (TRACK_H if i % 2 == 0 else TRACK_W)) for i, v in enumerate(p.face_box)]
                face_tpl = self._extract(gray, (fx1 + fx2) // 2, (fy1 + fy2) // 2, int((fx2 - fx1) * 1.1), int((fy2 - fy1) * 1.1), 10, 28)
            if body_tpl is not None:
                self.templates[p.track_id] = {"body": body_tpl, "face": face_tpl}

    def _extract(self, gray: np.ndarray, cx: int, cy: int, rw: int, rh: int, lo: int, hi: int):
        tw, th = max(lo, min(hi, rw)), max(lo, min(hi, rh))
        x0 = max(0, min(TRACK_W - tw, cx - tw // 2))
        y0 = max(0, min(TRACK_H - th, cy - th // 2))
        patch = gray[y0 : y0 + th, x0 : x0 + tw].copy()
        if patch.shape != (th, tw) or patch.std() < 4.0:
            return None
        return {"patch": patch, "x0": x0, "y0": y0, "tw": tw, "th": th}

    def _step(self, gray: np.ndarray, tpl: dict[str, Any], radius: int, smooth: float) -> tuple[float, float, bool]:
        x0, y0, tw, th = tpl["x0"], tpl["y0"], tpl["tw"], tpl["th"]
        sx1, sy1 = max(0, x0 - radius), max(0, y0 - radius)
        sx2, sy2 = min(TRACK_W, x0 + tw + radius), min(TRACK_H, y0 + th + radius)
        region = gray[sy1:sy2, sx1:sx2]
        if region.shape[0] < th or region.shape[1] < tw:
            return 0.0, 0.0, False
        res = cv2.matchTemplate(region, tpl["patch"], cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.45:
            return 0.0, 0.0, False
        nx0 = sx1 + max_loc[0]
        ny0 = sy1 + max_loc[1]
        dx = (nx0 - x0) * smooth
        dy = (ny0 - y0) * smooth
        tpl["x0"] = int(max(0, min(TRACK_W - tw, round(x0 + dx))))
        tpl["y0"] = int(max(0, min(TRACK_H - th, round(y0 + dy))))
        return dx, dy, True

    def update(self, frame_bgr: np.ndarray, people: list[DetectedPerson]) -> list[DetectedPerson]:
        if not people or not self.templates:
            return people
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (TRACK_W, TRACK_H)), cv2.COLOR_BGR2GRAY)
        for p in people:
            entry = self.templates.get(p.track_id)
            if not entry:
                continue
            dx, dy, _ = self._step(gray, entry["body"], 16, 0.62)
            bdx = int(round((dx / TRACK_W) * 1000))
            bdy = int(round((dy / TRACK_H) * 1000))
            bh, bw = p.box[2] - p.box[0], p.box[3] - p.box[1]
            ny1 = max(0, min(1000 - bh, p.box[0] + bdy))
            nx1 = max(0, min(1000 - bw, p.box[1] + bdx))
            p.box = [ny1, nx1, ny1 + bh, nx1 + bw]
            if p.polygon:
                p.polygon = [[max(0, min(1000, py + bdy)), max(0, min(1000, px + bdx))] for py, px in p.polygon]
            if len(p.face_box) == 4:
                fdx, fdy = bdx, bdy
                if entry["face"] is not None:
                    raw_fdx, raw_fdy, locked = self._step(gray, entry["face"], 10, 0.70)
                    if locked:
                        fdx = int(round((raw_fdx / TRACK_W) * 1000))
                        fdy = int(round((raw_fdy / TRACK_H) * 1000))
                fh, fw = p.face_box[2] - p.face_box[0], p.face_box[3] - p.face_box[1]
                fy1 = max(p.box[0], min(p.box[2] - fh, p.face_box[0] + fdy))
                fx1 = max(p.box[1], min(p.box[3] - fw, p.face_box[1] + fdx))
                p.face_box = [fy1, fx1, fy1 + fh, fx1 + fw]
        return people


# -----------------------------------------------------------------------------
# Drawing & Manual Cutout Saving
# -----------------------------------------------------------------------------
def draw_overlay(
    frame: np.ndarray,
    people: list[DetectedPerson],
    animals: list[DetectedAnimal],
    alpha_mask: Optional[np.ndarray],
    selected_id: Optional[int],
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Live cyan preview silhouette before first Cloud Vision scan returns boxes
    if alpha_mask is not None and not people:
        tint = np.zeros_like(out)
        tint[:] = (193, 208, 53)  # BGR cyan
        m = (alpha_mask / 255.0)[..., None] * 0.25
        out = (out * (1.0 - m) + tint * m).astype(np.uint8)
        edges = cv2.Canny((alpha_mask > 128).astype(np.uint8) * 255, 50, 150)
        out[edges > 0] = (212, 234, 94)

    for p in people:
        y1 = int((p.box[0] / 1000.0) * h)
        x1 = int((p.box[1] / 1000.0) * w)
        y2 = int((p.box[2] / 1000.0) * h)
        x2 = int((p.box[3] / 1000.0) * w)
        is_known = p.status == "known"
        color = (94, 197, 34) if is_known else (68, 68, 239)  # BGR green vs red
        face_color = (172, 239, 134) if is_known else (165, 165, 252)
        thick = 3 if selected_id == p.track_id else 2

        if alpha_mask is not None:
            sub_mask = alpha_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            sub_out = out[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            if sub_mask.size > 0 and sub_out.size > 0:
                m = (sub_mask / 255.0)[..., None] * 0.28
                tint = np.full_like(sub_out, color)
                out[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = (
                    sub_out * (1.0 - m) + tint * m
                ).astype(np.uint8)
                edges = cv2.Canny((sub_mask > 128).astype(np.uint8) * 255, 50, 150)
                sub_out = out[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                sub_out[edges > 0] = color
        elif len(p.polygon) >= 3:
            pts = np.array([[(pt[1] / 1000.0) * w, (pt[0] / 1000.0) * h] for pt in p.polygon], dtype=np.int32)
            layer = out.copy()
            cv2.fillPoly(layer, [pts], color)
            out = cv2.addWeighted(layer, 0.22, out, 0.78, 0)
            cv2.polylines(out, [pts], True, color, 1)

        # Outer green (known) / red (unknown) frame + corner brackets
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        cl = min(18, max(6, (x2 - x1) // 5), max(6, (y2 - y1) // 5))
        for cx, cy, dx, dy in (
            (x1, y1, cl, cl),
            (x2, y1, -cl, cl),
            (x1, y2, cl, -cl),
            (x2, y2, -cl, -cl),
        ):
            cv2.line(out, (cx, cy), (cx + dx, cy), color, thick + 2)
            cv2.line(out, (cx, cy), (cx, cy + dy), color, thick + 2)

        # Precision face frame with corner ticks
        if len(p.face_box) == 4:
            fy1 = int((p.face_box[0] / 1000.0) * h)
            fx1 = int((p.face_box[1] / 1000.0) * w)
            fy2 = int((p.face_box[2] / 1000.0) * h)
            fx2 = int((p.face_box[3] / 1000.0) * w)
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), face_color, 1)
            fl = min(12, max(4, (fx2 - fx1) // 4), max(4, (fy2 - fy1) // 4))
            for cx, cy, dx, dy in (
                (fx1, fy1, fl, fl),
                (fx2, fy1, -fl, fl),
                (fx1, fy2, fl, -fl),
                (fx2, fy2, -fl, -fl),
            ):
                cv2.line(out, (cx, cy), (cx + dx, cy), face_color, 2)
                cv2.line(out, (cx, cy), (cx, cy + dy), face_color, 2)

        age_s = f"{p.age_estimate}y" if p.age_estimate else "?"
        label = (
            f"{p.matched_name} | {p.matched_batch} [{p.gender_estimate}, {age_s}]"
            if is_known
            else f"UNKNOWN PERSON [{p.gender_estimate}, {age_s}]"
        )
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(th + 8, y1)
        cv2.rectangle(out, (x1, ly - th - 8), (min(w, x1 + tw + 12), ly), color, -1)
        cv2.putText(out, label, (x1 + 6, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    for a in animals:
        y1 = int((a.box[0] / 1000.0) * h)
        x1 = int((a.box[1] / 1000.0) * w)
        y2 = int((a.box[2] / 1000.0) * h)
        x2 = int((a.box[3] / 1000.0) * w)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 140, 225), 2)
        label = f"{a.species} {int(a.confidence * 100)}%"
        cv2.putText(out, label, (x1 + 4, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 140, 225), 2)

    return out


def save_selected_person(
    frame: np.ndarray,
    person: DetectedPerson,
    alpha_mask: Optional[np.ndarray],
    logger: EventLogger,
    arduino_code: str,
) -> Path:
    h, w = frame.shape[:2]
    y1 = max(0, int((person.box[0] / 1000.0) * h))
    x1 = max(0, int((person.box[1] / 1000.0) * w))
    y2 = min(h, int((person.box[2] / 1000.0) * h))
    x2 = min(w, int((person.box[3] / 1000.0) * w))

    name = person.matched_name if person.status == "known" else "Unknown_Person"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = SAVED_DIR / f"{safe_name(name)}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)

    body = frame[y1:y2, x1:x2].copy()
    cv2.imwrite(str(folder / "body.jpg"), body)

    if alpha_mask is not None:
        local_alpha = alpha_mask[y1:y2, x1:x2]
    elif len(person.polygon) >= 3:
        local_alpha = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        pts = np.array([[(pt[1] / 1000.0) * w - x1, (pt[0] / 1000.0) * h - y1] for pt in person.polygon], dtype=np.int32)
        cv2.fillPoly(local_alpha, [pts], 255)
    else:
        local_alpha = np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)

    rgba = np.dstack([body, local_alpha])
    cv2.imwrite(str(folder / "segmented.png"), rgba)

    if len(person.face_box) == 4:
        fy1, fx1, fy2, fx2 = [int((v / 1000.0) * (h if i % 2 == 0 else w)) for i, v in enumerate(person.face_box)]
        pad_x = max(6, int((fx2 - fx1) * 0.16))
        pad_top = max(8, int((fy2 - fy1) * 0.22))
        pad_bot = max(6, int((fy2 - fy1) * 0.12))
        face = frame[max(0, fy1 - pad_top) : min(h, fy2 + pad_bot), max(0, fx1 - pad_x) : min(w, fx2 + pad_x)]
        if face.size > 0:
            cv2.imwrite(str(folder / "face.jpg"), face)

    logger.log(
        event="Manual image save",
        person_name=person.matched_name if person.status == "known" else "Unknown Person",
        batch=person.matched_batch,
        track_id=str(person.track_id),
        age=str(person.age_estimate or ""),
        gender=person.gender_estimate,
        confidence=f"{person.confidence:.3f}",
        arduino_val=arduino_code,
        saved_path=str(folder),
    )
    print(f"[SAVED] {folder}")
    return folder


# -----------------------------------------------------------------------------
# Main Surveillance Loop
# -----------------------------------------------------------------------------
def run_surveillance(args: argparse.Namespace) -> None:
    db = PeopleDatabase()
    logger = EventLogger()
    arduino = ArduinoLink(args.arduino_port, args.baud)
    voice = VoiceAlerter(enabled=not args.no_voice)
    vision = CloudVisionAnalyzer(
        confidence_threshold=args.conf,
        match_threshold=args.match_threshold,
        detect_animals=not args.no_animals,
        two_pass=not args.single_pass,
    )
    segmenter = MediaPipeSegmenter(enabled=not args.no_mediapipe)
    tracker = MotionTracker()

    src: Any = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/video source: {args.source}")

    state_lock = threading.Lock()
    people: list[DetectedPerson] = []
    animals: list[DetectedAnimal] = []
    selected_id: Optional[int] = None
    last_alpha: Optional[np.ndarray] = None
    current_displayed: Optional[np.ndarray] = None
    current_code = "0"
    stop_event = threading.Event()
    latency_buffer: deque[tuple[float, np.ndarray]] = deque()
    last_logged_at: dict[str, float] = {}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal selected_id
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        nx, ny = (x / FRAME_W) * 1000.0, (y / FRAME_H) * 1000.0
        with state_lock:
            hits = [p for p in people if p.box[1] <= nx <= p.box[3] and p.box[0] <= ny <= p.box[2]]
            if hits:
                chosen = min(hits, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))
                selected_id = chosen.track_id
                label = chosen.matched_name if chosen.status == "known" else "Unknown Person"
                print(f"[SELECT] Selected {label}. Press '{args.save_key}' to save.")

    def worker() -> None:
        nonlocal people, animals, current_code
        while not stop_event.is_set():
            with state_lock:
                snap = current_displayed.copy() if current_displayed is not None else None
                anchors = [(p.track_id, list(p.box)) for p in people]
            if snap is None:
                time.sleep(0.2)
                continue
            try:
                refs = db.load_references()
                det_people, det_animals = vision.analyze_frame(snap, refs)

                with state_lock:
                    # Keep live tracked boxes smooth without snapping backward
                    merged: list[DetectedPerson] = []
                    for dp in det_people:
                        match_anchor = next((a for a in anchors if box_iou(a[1], dp.box) >= 0.25), None)
                        live_match = (
                            next((lp for lp in people if lp.track_id == match_anchor[0]), None)
                            if match_anchor
                            else None
                        )
                        if live_match is not None:
                            shift_y = live_match.box[0] - match_anchor[1][0]
                            shift_x = live_match.box[1] - match_anchor[1][1]
                            dp.track_id = live_match.track_id
                            dp.box = list(live_match.box)
                            dp.polygon = list(live_match.polygon)
                            if len(dp.face_box) == 4:
                                fh, fw = dp.face_box[2] - dp.face_box[0], dp.face_box[3] - dp.face_box[1]
                                fy1 = max(dp.box[0], min(dp.box[2] - fh, dp.face_box[0] + shift_y))
                                fx1 = max(dp.box[1], min(dp.box[3] - fw, dp.face_box[1] + shift_x))
                                dp.face_box = [fy1, fx1, fy1 + fh, fx1 + fw]
                        merged.append(dp)
                    people = merged
                    animals = det_animals
                    tracker.seed(current_displayed if current_displayed is not None else snap, people)

                code = compute_arduino_code(det_people, det_animals)
                current_code = code
                arduino.send(code)

                if any(p.status == "unknown" for p in det_people) or det_animals:
                    voice.trigger()

                now_t = time.time()
                for p in det_people:
                    key = f"k-{p.matched_batch}" if p.status == "known" else f"u-{p.track_id}"
                    cooldown = 30.0 if p.status == "known" else 12.0
                    if now_t - last_logged_at.get(key, 0.0) >= cooldown:
                        last_logged_at[key] = now_t
                        logger.log(
                            event="Known person detected" if p.status == "known" else "Unknown person detected",
                            person_name=p.matched_name if p.status == "known" else "Unknown Person",
                            batch=p.matched_batch,
                            track_id=str(p.track_id),
                            age=str(p.age_estimate or ""),
                            gender=p.gender_estimate,
                            confidence=f"{p.confidence:.3f}",
                            arduino_val=code,
                        )
                for a in det_animals:
                    key = f"a-{a.species}"
                    if now_t - last_logged_at.get(key, 0.0) >= 10.0:
                        last_logged_at[key] = now_t
                        logger.log(
                            event="Animal detected",
                            species=a.species,
                            confidence=f"{a.confidence:.3f}",
                            arduino_val=code,
                        )
            except Exception as exc:
                print(f"[VISION] Error: {exc}")

            stop_event.wait(max(1.0, args.interval))

    window_name = "SENTINEL 3D — Cloud Vision & MediaPipe Segmentation"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    bg = threading.Thread(target=worker, daemon=True)
    bg.start()

    print(f"[LIVE] Press '{args.save_key}' to save selected person, 'q' to quit.")
    latency_sec = max(0.0, args.latency_ms / 1000.0)

    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            frame = cover_resize(raw, FRAME_W, FRAME_H)
            now = time.monotonic()

            if latency_sec > 0:
                latency_buffer.append((now, frame))
                displayed = latency_buffer[0][1]
                while len(latency_buffer) > 1 and (now - latency_buffer[0][0]) > latency_sec:
                    displayed = latency_buffer.popleft()[1]
            else:
                displayed = frame

            alpha = segmenter.compute_alpha(displayed)
            with state_lock:
                current_displayed = displayed
                last_alpha = alpha
                people = tracker.update(displayed, people)
                view = draw_overlay(displayed, people, animals, alpha, selected_id)

            cv2.imshow(window_name, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(args.save_key.lower()[0]):
                with state_lock:
                    sel = next((p for p in people if p.track_id == selected_id), None)
                    if sel is not None and current_displayed is not None:
                        save_selected_person(current_displayed, sel, last_alpha, logger, current_code)
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        segmenter.close()
        arduino.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="SENTINEL 3D Cloud Vision + MediaPipe + Arduino Python Engine")
    parser.add_argument("--source", default="0", help="Camera index (0) or video file/URL")
    parser.add_argument("--latency-ms", type=int, default=800, help="Camera feed delay buffer in ms (default: 800)")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between Cloud Vision scans (default: 2.0)")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold (default: 0.4)")
    parser.add_argument("--match-threshold", type=float, default=0.42, help="Face match threshold (default: 0.42)")
    parser.add_argument("--arduino-port", default=None, help="Arduino serial port, e.g. COM4 or /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=9600, help="Arduino serial baud rate (default: 9600)")
    parser.add_argument("--save-key", default="s", help="Key to save selected person (default: s)")
    parser.add_argument("--single-pass", action="store_true", help="Disable Pass 2 head-crop refinement")
    parser.add_argument("--no-animals", action="store_true", help="Disable animal detection")
    parser.add_argument("--no-mediapipe", action="store_true", help="Disable MediaPipe segmentation")
    parser.add_argument("--no-voice", action="store_true", help="Disable pyttsx3 voice alerts")
    # Enrollment CLI shortcut
    parser.add_argument("--enroll", default=None, help="Enroll a known person name and exit")
    parser.add_argument("--batch", default="ID-1", help="Batch / ID number for --enroll")
    parser.add_argument("--photo", default=None, help="Reference face image path for --enroll")
    args = parser.parse_args()

    if args.enroll:
        if not args.photo:
            raise SystemExit("Provide --photo <path> when using --enroll.")
        PeopleDatabase().enroll(args.enroll, args.batch, Path(args.photo))
        return

    run_surveillance(args)


if __name__ == "__main__":
    main()
