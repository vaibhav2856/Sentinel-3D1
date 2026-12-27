import type { DetectedAnimal, DetectedPerson, SpectrumMode } from "../types";

const THERMAL_STOPS: Array<[number, number, number]> = [
  [8, 6, 28],
  [58, 15, 110],
  [136, 34, 106],
  [208, 72, 68],
  [247, 146, 25],
  [252, 245, 168],
];

const THERMAL_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  const segs = THERMAL_STOPS.length - 1;
  for (let i = 0; i < 256; i += 1) {
    const t = (i / 255) * segs;
    const idx = Math.min(segs - 1, Math.floor(t));
    const frac = t - idx;
    const c0 = THERMAL_STOPS[idx];
    const c1 = THERMAL_STOPS[idx + 1];
    lut[i * 3] = Math.round(c0[0] + (c1[0] - c0[0]) * frac);
    lut[i * 3 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * frac);
    lut[i * 3 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * frac);
  }
  return lut;
})();

export function formatTimestampParts(dateObj = new Date()) {
  const pad = (n: number) => String(n).padStart(2, "0");
  const date = `${dateObj.getFullYear()}-${pad(dateObj.getMonth() + 1)}-${pad(dateObj.getDate())}`;
  const time = `${pad(dateObj.getHours())}:${pad(dateObj.getMinutes())}:${pad(dateObj.getSeconds())}`;
  return { date, time, dateTime: `${date} ${time}` };
}

export function boxIoU(a: number[], b: number[]): number {
  if (a.length !== 4 || b.length !== 4) return 0;
  const y1 = Math.max(a[0], b[0]);
  const x1 = Math.max(a[1], b[1]);
  const y2 = Math.min(a[2], b[2]);
  const x2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, y2 - y1) * Math.max(0, x2 - x1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function pointInPerson(person: DetectedPerson, normY: number, normX: number): boolean {
  const [ymin, xmin, ymax, xmax] = person.box;
  if (person.box.length !== 4) return false;
  if (normY < ymin || normY > ymax || normX < xmin || normX > xmax) return false;
  if (person.polygon && person.polygon.length >= 3) {
    let inside = false;
    const pts = person.polygon;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const yi = pts[i][0];
      const xi = pts[i][1];
      const yj = pts[j][0];
      const xj = pts[j][1];
      const intersect =
        yi > normY !== yj > normY &&
        normX < ((xj - xi) * (normY - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }
  return true;
}

/**
 * Draw any source video/image into an exact destination canvas using center-crop cover
 * so 4:3 display boxes, Cloud Vision coordinates, and mouse clicks align 1:1.
 */
export function drawSourceCover(
  ctx: CanvasRenderingContext2D,
  source: HTMLVideoElement | HTMLImageElement,
  dstW: number,
  dstH: number
): boolean {
  const srcW =
    source instanceof HTMLVideoElement ? source.videoWidth : source.naturalWidth;
  const srcH =
    source instanceof HTMLVideoElement ? source.videoHeight : source.naturalHeight;
  if (!srcW || !srcH) return false;

  const srcAspect = srcW / srcH;
  const dstAspect = dstW / dstH;
  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;

  if (srcAspect > dstAspect) {
    sw = srcH * dstAspect;
    sx = (srcW - sw) / 2;
  } else if (srcAspect < dstAspect) {
    sh = srcW / dstAspect;
    sy = (srcH - sh) / 2;
  }

  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, dstW, dstH);
  return true;
}

export function applySpectrumFilter(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  mode: SpectrumMode
) {
  if (mode === "rgb") return;
  const imgData = ctx.getImageData(0, 0, width, height);
  const d = imgData.data;
  const gain = mode === "ir_l" ? 1.18 : 1.08;
  for (let i = 0; i < d.length; i += 4) {
    const lum = Math.min(
      255,
      Math.max(
        0,
        Math.round((0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2] - 128) * gain + 128)
      )
    );
    if (mode === "thermal") {
      const idx = lum * 3;
      d[i] = THERMAL_LUT[idx];
      d[i + 1] = THERMAL_LUT[idx + 1];
      d[i + 2] = THERMAL_LUT[idx + 2];
    } else {
      d[i] = lum;
      d[i + 1] = lum;
      d[i + 2] = lum;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

export function compressCanvasToDataUrl(
  canvas: HTMLCanvasElement,
  maxDim = 420,
  maxChars = 56000
): string {
  const scale = Math.min(1, maxDim / Math.max(canvas.width, canvas.height));
  const target = document.createElement("canvas");
  target.width = Math.max(1, Math.round(canvas.width * scale));
  target.height = Math.max(1, Math.round(canvas.height * scale));
  const tctx = target.getContext("2d");
  if (!tctx) return canvas.toDataURL("image/jpeg", 0.7);
  tctx.drawImage(canvas, 0, 0, target.width, target.height);

  let quality = 0.84;
  let out = target.toDataURL("image/jpeg", quality);
  while (out.length > maxChars && quality > 0.25) {
    quality -= 0.12;
    out = target.toDataURL("image/jpeg", quality);
  }
  if (out.length > maxChars) {
    const smaller = document.createElement("canvas");
    smaller.width = Math.max(48, Math.round(target.width * 0.65));
    smaller.height = Math.max(48, Math.round(target.height * 0.65));
    const sctx = smaller.getContext("2d");
    if (sctx) {
      sctx.drawImage(target, 0, 0, smaller.width, smaller.height);
      out = smaller.toDataURL("image/jpeg", 0.65);
    }
  }
  return out;
}

export async function fileToCompressedDataUrl(
  file: File,
  maxDim = 480,
  maxChars = 56000
): Promise<string> {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas unavailable.");
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  return compressCanvasToDataUrl(canvas, maxDim, maxChars);
}

export function captureFrameCanvas(
  source: HTMLVideoElement | HTMLImageElement,
  spectrum: SpectrumMode,
  targetW = 800,
  targetH = 600
): { canvas: HTMLCanvasElement; dataUrl: string } | null {
  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  if (!drawSourceCover(ctx, source, targetW, targetH)) return null;
  applySpectrumFilter(ctx, targetW, targetH, spectrum);
  const dataUrl = canvas.toDataURL("image/jpeg", 0.82);
  return { canvas, dataUrl };
}

export interface FaceCropWithBounds {
  imageBase64: string;
  bounds: [number, number, number, number]; // [ymin, xmin, ymax, xmax] in 0..1000 frame coords
}

export function extractFaceCropWithBounds(
  frameCanvas: HTMLCanvasElement,
  faceBox: number[],
  personBox?: number[]
): FaceCropWithBounds | null {
  if (faceBox.length !== 4) return null;
  const w = frameCanvas.width;
  const h = frameCanvas.height;
  const [ymin, xmin, ymax, xmax] = faceBox;
  const rawW = ((xmax - xmin) / 1000) * w;
  const rawH = ((ymax - ymin) / 1000) * h;
  // Generous padding so Pass 2 sees the whole head even if Pass 1 drifted slightly
  const padX = Math.max(16, rawW * 0.45);
  const padTop = Math.max(16, rawH * 0.45);
  const padBottom = Math.max(14, rawH * 0.35);

  const minPxX = personBox && personBox.length === 4 ? Math.max(0, Math.floor((personBox[1] / 1000) * w - 12)) : 0;
  const maxPxX = personBox && personBox.length === 4 ? Math.min(w, Math.ceil((personBox[3] / 1000) * w + 12)) : w;
  const minPxY = personBox && personBox.length === 4 ? Math.max(0, Math.floor((personBox[0] / 1000) * h - 12)) : 0;
  const maxPxY = personBox && personBox.length === 4 ? Math.min(h, Math.ceil((personBox[2] / 1000) * h + 12)) : h;

  const x1 = Math.max(minPxX, Math.floor((xmin / 1000) * w - padX));
  const y1 = Math.max(minPxY, Math.floor((ymin / 1000) * h - padTop));
  const x2 = Math.min(maxPxX, Math.ceil((xmax / 1000) * w + padX));
  const y2 = Math.min(maxPxY, Math.ceil((ymax / 1000) * h + padBottom));
  const cw = x2 - x1;
  const ch = y2 - y1;
  if (cw < 20 || ch < 20) return null;

  const crop = document.createElement("canvas");
  crop.width = cw;
  crop.height = ch;
  crop.getContext("2d")?.drawImage(frameCanvas, x1, y1, cw, ch, 0, 0, cw, ch);
  return {
    imageBase64: compressCanvasToDataUrl(crop, 360, 48000),
    bounds: [
      (y1 / h) * 1000,
      (x1 / w) * 1000,
      (y2 / h) * 1000,
      (x2 / w) * 1000,
    ],
  };
}

export function extractFaceCropForVerify(
  frameCanvas: HTMLCanvasElement,
  faceBox: number[]
): string | null {
  return extractFaceCropWithBounds(frameCanvas, faceBox)?.imageBase64 ?? null;
}

export function projectRefinedFaceBox(
  refinedInCrop: number[],
  cropBounds: [number, number, number, number],
  personBox: number[]
): number[] | null {
  if (refinedInCrop.length !== 4 || cropBounds.length !== 4) return null;
  const [cy1, cx1, cy2, cx2] = cropBounds;
  const ch = cy2 - cy1;
  const cw = cx2 - cx1;
  if (ch <= 0 || cw <= 0) return null;

  let y1 = cy1 + (refinedInCrop[0] / 1000) * ch;
  let x1 = cx1 + (refinedInCrop[1] / 1000) * cw;
  let y2 = cy1 + (refinedInCrop[2] / 1000) * ch;
  let x2 = cx1 + (refinedInCrop[3] / 1000) * cw;

  if (personBox.length === 4) {
    y1 = Math.max(personBox[0], Math.min(personBox[2], y1));
    x1 = Math.max(personBox[1], Math.min(personBox[3], x1));
    y2 = Math.max(personBox[0], Math.min(personBox[2], y2));
    x2 = Math.max(personBox[1], Math.min(personBox[3], x2));
  }
  const fh = y2 - y1;
  const fw = x2 - x1;
  if (fh < 10 || fw < 8) return null;
  return [Math.round(y1), Math.round(x1), Math.round(y2), Math.round(x2)];
}

export interface SegmentationMasks {
  maskCanvas: HTMLCanvasElement;
  edgeCanvas: HTMLCanvasElement;
  hasForeground: boolean;
}

let maskTintScratch: HTMLCanvasElement | null = null;
let edgeTintScratch: HTMLCanvasElement | null = null;

function ensureTintCanvas(
  existing: HTMLCanvasElement | null,
  src: HTMLCanvasElement,
  fillStyle: string
): HTMLCanvasElement {
  const c = existing || document.createElement("canvas");
  if (c.width !== src.width || c.height !== src.height) {
    c.width = src.width;
    c.height = src.height;
  }
  const ctx = c.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(src, 0, 0);
    ctx.globalCompositeOperation = "source-in";
    ctx.fillStyle = fillStyle;
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.globalCompositeOperation = "source-over";
  }
  return c;
}

export function drawDetectionsOverlay(
  canvas: HTMLCanvasElement,
  people: DetectedPerson[],
  animals: DetectedAnimal[],
  selectedTrackId: number | null,
  showMasks: boolean,
  segMasks?: SegmentationMasks | null
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const hasMpMask = Boolean(segMasks && segMasks.hasForeground && segMasks.maskCanvas.width > 0);

  // Live MediaPipe silhouette preview before Cloud Vision returns identity boxes
  if (showMasks && hasMpMask && segMasks && people.length === 0) {
    maskTintScratch = ensureTintCanvas(
      maskTintScratch,
      segMasks.maskCanvas,
      "rgba(53, 208, 193, 0.28)"
    );
    edgeTintScratch = ensureTintCanvas(
      edgeTintScratch,
      segMasks.edgeCanvas,
      "rgba(94, 234, 212, 0.9)"
    );
    ctx.drawImage(maskTintScratch, 0, 0, w, h);
    ctx.drawImage(edgeTintScratch, 0, 0, w, h);
  }

  const toPx = (box: number[]) => ({
    y1: (box[0] / 1000) * h,
    x1: (box[1] / 1000) * w,
    y2: (box[2] / 1000) * h,
    x2: (box[3] / 1000) * w,
  });

  for (const person of people) {
    if (person.box.length !== 4) continue;
    const { x1, y1, x2, y2 } = toPx(person.box);
    const bw = Math.max(4, x2 - x1);
    const bh = Math.max(4, y2 - y1);
    const isKnown = person.status === "known";
    const isPending = person.status === "pending";
    const isSelected = selectedTrackId !== null && selectedTrackId === person.trackId;
    const boxStroke = isKnown ? "#22c55e" : isPending ? "#00afd8" : "#ef4444";
    const badgeColor = isKnown ? "#16a34a" : isPending ? "#00afd8" : "#dc2626";
    const polyFill = isKnown
      ? isSelected
        ? "rgba(34, 197, 94, 0.36)"
        : "rgba(34, 197, 94, 0.28)"
      : isPending
      ? "rgba(0, 175, 225, 0.24)"
      : isSelected
      ? "rgba(239, 68, 68, 0.36)"
      : "rgba(239, 68, 68, 0.28)";
    const edgeColor = isKnown ? "#4ade80" : isPending ? "#38bdf8" : "#f87171";

    if (showMasks && hasMpMask && segMasks) {
      // Pixel-accurate pretrained MediaPipe silhouette mask tinted green (known) / red (unknown)
      maskTintScratch = ensureTintCanvas(maskTintScratch, segMasks.maskCanvas, polyFill);
      edgeTintScratch = ensureTintCanvas(edgeTintScratch, segMasks.edgeCanvas, edgeColor);
      ctx.save();
      ctx.beginPath();
      ctx.rect(x1, y1, bw, bh);
      ctx.clip();
      ctx.drawImage(maskTintScratch, 0, 0, w, h);
      ctx.drawImage(edgeTintScratch, 0, 0, w, h);
      ctx.restore();
    } else if (person.polygon && person.polygon.length >= 3) {
      ctx.beginPath();
      person.polygon.forEach(([py, px], i) => {
        const sx = (px / 1000) * w;
        const sy = (py / 1000) * h;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      if (showMasks) {
        ctx.fillStyle = polyFill;
        ctx.fill();
      }
      ctx.strokeStyle = boxStroke;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    } else if (showMasks) {
      ctx.fillStyle = polyFill;
      ctx.fillRect(x1, y1, bw, bh);
    }

    ctx.save();
    ctx.strokeStyle = boxStroke;
    ctx.lineWidth = isSelected ? 3.5 : 2.5;
    ctx.shadowColor = isKnown ? "rgba(34, 197, 94, 0.45)" : isPending ? "rgba(0, 175, 225, 0.35)" : "rgba(239, 68, 68, 0.45)";
    ctx.shadowBlur = isSelected ? 10 : 5;
    ctx.strokeRect(x1, y1, bw, bh);

    // Crisp corner brackets in matching green (known) / red (unknown)
    const cLen = Math.min(18, bw * 0.22, bh * 0.22);
    ctx.lineWidth = isSelected ? 5 : 4;
    ctx.beginPath();
    ctx.moveTo(x1, y1 + cLen);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 + cLen, y1);
    ctx.moveTo(x2 - cLen, y1);
    ctx.lineTo(x2, y1);
    ctx.lineTo(x2, y1 + cLen);
    ctx.moveTo(x1, y2 - cLen);
    ctx.lineTo(x1, y2);
    ctx.lineTo(x1 + cLen, y2);
    ctx.moveTo(x2 - cLen, y2);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x2, y2 - cLen);
    ctx.stroke();
    ctx.restore();

    if (person.faceBox && person.faceBox.length === 4) {
      const f = toPx(person.faceBox);
      const fw = Math.max(6, f.x2 - f.x1);
      const fh = Math.max(6, f.y2 - f.y1);
      const faceStroke = isKnown ? "#86efac" : isPending ? "#f8fafc" : "#fca5a5";
      ctx.save();
      ctx.strokeStyle = faceStroke;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(f.x1, f.y1, fw, fh);
      ctx.setLineDash([]);

      // Razor-sharp L-shaped face framing corners
      const fLen = Math.min(12, fw * 0.26, fh * 0.26);
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(f.x1, f.y1 + fLen);
      ctx.lineTo(f.x1, f.y1);
      ctx.lineTo(f.x1 + fLen, f.y1);
      ctx.moveTo(f.x2 - fLen, f.y1);
      ctx.lineTo(f.x2, f.y1);
      ctx.lineTo(f.x2, f.y1 + fLen);
      ctx.moveTo(f.x1, f.y2 - fLen);
      ctx.lineTo(f.x1, f.y2);
      ctx.lineTo(f.x1 + fLen, f.y2);
      ctx.moveTo(f.x2 - fLen, f.y2);
      ctx.lineTo(f.x2, f.y2);
      ctx.lineTo(f.x2, f.y2 - fLen);
      ctx.stroke();

      // Subtle center-crosshair ticks on outer midpoints for visual alignment precision
      const midX = f.x1 + fw / 2;
      const midY = f.y1 + fh / 2;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(midX, f.y1 - 2);
      ctx.lineTo(midX, f.y1 + 3);
      ctx.moveTo(midX, f.y2 - 3);
      ctx.lineTo(midX, f.y2 + 2);
      ctx.moveTo(f.x1 - 2, midY);
      ctx.lineTo(f.x1 + 3, midY);
      ctx.moveTo(f.x2 - 3, midY);
      ctx.lineTo(f.x2 + 2, midY);
      ctx.stroke();
      ctx.restore();
    }

    const ageStr = person.ageEstimate !== null ? `${person.ageEstimate}y` : "?";
    const ag =
      person.ageEstimate !== null || person.genderEstimate
        ? ` [${person.genderEstimate || "?"}, ${ageStr}]`
        : "";
    const label = isKnown
      ? `${person.matchedName} | ${person.matchedBatch || "ID"}${ag}`
      : isPending
      ? `IDENTIFYING...${ag}`
      : `UNKNOWN PERSON${ag}`;

    ctx.font = "600 12px 'DM Sans', system-ui, sans-serif";
    const metrics = ctx.measureText(label);
    const padX = 7;
    const boxH = 22;
    const labelY = Math.max(boxH, y1);
    ctx.fillStyle = badgeColor;
    ctx.fillRect(x1, labelY - boxH, Math.min(w - x1, metrics.width + padX * 2), boxH);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(label, x1 + padX, labelY - 7);
  }

  for (const animal of animals) {
    if (animal.box.length !== 4) continue;
    const { x1, y1, x2, y2 } = toPx(animal.box);
    const bw = Math.max(4, x2 - x1);
    const bh = Math.max(4, y2 - y1);
    const stroke = "#E18C28";

    if (showMasks) {
      ctx.fillStyle = "rgba(225, 140, 40, 0.18)";
      ctx.fillRect(x1, y1, bw, bh);
    }
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, bw, bh);

    const label = `${animal.species} ${Math.round(animal.confidence * 100)}%`;
    ctx.font = "600 12px 'DM Sans', system-ui, sans-serif";
    const metrics = ctx.measureText(label);
    const padX = 7;
    const boxH = 22;
    const labelY = Math.max(boxH, y1);
    ctx.fillStyle = stroke;
    ctx.fillRect(x1, labelY - boxH, Math.min(w - x1, metrics.width + padX * 2), boxH);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(label, x1 + padX, labelY - 7);
  }
}

export function extractPersonCrops(
  frameCanvas: HTMLCanvasElement,
  person: DetectedPerson,
  segMaskCanvas?: HTMLCanvasElement | null
): { bodyDataUrl: string; cutoutDataUrl: string; faceDataUrl: string } {
  const w = frameCanvas.width;
  const h = frameCanvas.height;
  const [ymin, xmin, ymax, xmax] = person.box;
  const x1 = Math.max(0, Math.floor((xmin / 1000) * w));
  const y1 = Math.max(0, Math.floor((ymin / 1000) * h));
  const x2 = Math.min(w, Math.ceil((xmax / 1000) * w));
  const y2 = Math.min(h, Math.ceil((ymax / 1000) * h));
  const cw = Math.max(16, x2 - x1);
  const ch = Math.max(16, y2 - y1);

  const bodyCanvas = document.createElement("canvas");
  bodyCanvas.width = cw;
  bodyCanvas.height = ch;
  bodyCanvas.getContext("2d")?.drawImage(frameCanvas, x1, y1, cw, ch, 0, 0, cw, ch);
  const bodyDataUrl = compressCanvasToDataUrl(bodyCanvas, 340, 48000);

  const cutoutCanvas = document.createElement("canvas");
  cutoutCanvas.width = cw;
  cutoutCanvas.height = ch;
  const cctx = cutoutCanvas.getContext("2d", { willReadFrequently: true });
  let usedMpMask = false;
  if (cctx && segMaskCanvas && segMaskCanvas.width > 0 && segMaskCanvas.height > 0) {
    // Pixel-accurate MediaPipe alpha-mask cutout (transparent background removal)
    cctx.drawImage(frameCanvas, x1, y1, cw, ch, 0, 0, cw, ch);
    cctx.globalCompositeOperation = "destination-in";
    const mx1 = (x1 / w) * segMaskCanvas.width;
    const my1 = (y1 / h) * segMaskCanvas.height;
    const mw = (cw / w) * segMaskCanvas.width;
    const mh = (ch / h) * segMaskCanvas.height;
    cctx.drawImage(segMaskCanvas, mx1, my1, mw, mh, 0, 0, cw, ch);
    cctx.globalCompositeOperation = "source-over";

    // Sanity check: confirm mask captured visible foreground pixels before trusting it
    const check = cctx.getImageData(0, 0, cw, ch).data;
    let opaque = 0;
    const sampleStep = Math.max(4, Math.floor((cw * ch) / 400) * 4);
    for (let i = 3; i < check.length; i += sampleStep) {
      if (check[i] > 120) opaque += 1;
    }
    if (opaque >= 12) {
      usedMpMask = true;
    } else {
      cctx.clearRect(0, 0, cw, ch);
    }
  }
  if (cctx && !usedMpMask) {
    cctx.save();
    cctx.beginPath();
    if (person.polygon && person.polygon.length >= 3) {
      person.polygon.forEach(([py, px], idx) => {
        const lx = (px / 1000) * w - x1;
        const ly = (py / 1000) * h - y1;
        if (idx === 0) cctx.moveTo(lx, ly);
        else cctx.lineTo(lx, ly);
      });
      cctx.closePath();
    } else {
      cctx.ellipse(cw / 2, ch * 0.52, cw * 0.44, ch * 0.47, 0, 0, Math.PI * 2);
    }
    cctx.clip();
    cctx.drawImage(frameCanvas, x1, y1, cw, ch, 0, 0, cw, ch);
    cctx.restore();
  }
  const cutoutDataUrl = cutoutCanvas.toDataURL("image/png");

  let fx1: number;
  let fy1: number;
  let fx2: number;
  let fy2: number;

  if (person.faceBox && person.faceBox.length === 4) {
    const [fymin, fxmin, fymax, fxmax] = person.faceBox;
    const rawFx1 = (fxmin / 1000) * w;
    const rawFy1 = (fymin / 1000) * h;
    const rawFx2 = (fxmax / 1000) * w;
    const rawFy2 = (fymax / 1000) * h;
    const fbw = rawFx2 - rawFx1;
    const fbh = rawFy2 - rawFy1;
    // Balanced portrait framing: slightly more headroom on top, crisp side & chin margins
    const padX = Math.max(6, fbw * 0.16);
    const padTop = Math.max(8, fbh * 0.22);
    const padBottom = Math.max(6, fbh * 0.12);
    fx1 = Math.max(0, Math.floor(rawFx1 - padX));
    fy1 = Math.max(0, Math.floor(rawFy1 - padTop));
    fx2 = Math.min(w, Math.ceil(rawFx2 + padX));
    fy2 = Math.min(h, Math.ceil(rawFy2 + padBottom));
  } else {
    fx1 = Math.max(0, Math.floor(x1 + cw * 0.2));
    fy1 = y1;
    fx2 = Math.min(w, Math.ceil(x2 - cw * 0.2));
    fy2 = Math.min(h, Math.ceil(y1 + ch * 0.28));
  }

  const fw = Math.max(16, fx2 - fx1);
  const fh = Math.max(16, fy2 - fy1);
  const faceCanvas = document.createElement("canvas");
  faceCanvas.width = fw;
  faceCanvas.height = fh;
  faceCanvas.getContext("2d")?.drawImage(frameCanvas, fx1, fy1, fw, fh, 0, 0, fw, fh);
  const faceDataUrl = compressCanvasToDataUrl(faceCanvas, 220, 22000);

  return { bodyDataUrl, cutoutDataUrl, faceDataUrl };
}

export function speakVoiceAlert(message: string) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(message);
    utterance.rate = 1.0;
    utterance.volume = 1.0;
    window.speechSynthesis.speak(utterance);
  } catch {
    // Ignore speech restriction before interaction
  }
}

export function triggerDownload(dataUrl: string, filename: string) {
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
