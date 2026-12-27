import type { DetectedPerson } from "../types";

export const TRACK_W = 160;
export const TRACK_H = 120;

interface PatchModel {
  tw: number;
  th: number;
  patch: Float32Array;
  patchEnergy: number;
  cx: number;
  cy: number;
  vx: number;
  vy: number;
  confidence: number;
}

interface PersonTemplate {
  trackId: number;
  body: PatchModel;
  // Independent tight face template so head turns/nods stay accurately framed
  face: PatchModel | null;
}

export class ClientMotionTracker {
  private scratchCanvas: HTMLCanvasElement;
  private scratchCtx: CanvasRenderingContext2D | null;
  private grayBuffer: Float32Array;
  private templates: Map<number, PersonTemplate> = new Map();
  private hasFrame = false;

  constructor() {
    this.scratchCanvas = document.createElement("canvas");
    this.scratchCanvas.width = TRACK_W;
    this.scratchCanvas.height = TRACK_H;
    this.scratchCtx = this.scratchCanvas.getContext("2d", {
      willReadFrequently: true,
    });
    this.grayBuffer = new Float32Array(TRACK_W * TRACK_H);
  }

  public clear(): void {
    this.templates.clear();
    this.hasFrame = false;
  }

  public sampleGray(source: HTMLCanvasElement): Float32Array | null {
    if (!this.scratchCtx || !source.width || !source.height) return null;
    this.scratchCtx.drawImage(source, 0, 0, TRACK_W, TRACK_H);
    const data = this.scratchCtx.getImageData(0, 0, TRACK_W, TRACK_H).data;
    const out = this.grayBuffer;
    for (let i = 0, p = 0; i < out.length; i += 1, p += 4) {
      out[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
    this.hasFrame = true;
    return out;
  }

  private buildPatch(
    gray: Float32Array,
    cx: number,
    cy: number,
    tw: number,
    th: number
  ): { patch: Float32Array; energy: number } | null {
    const halfW = Math.floor(tw / 2);
    const halfH = Math.floor(th / 2);
    const x0 = Math.round(cx) - halfW;
    const y0 = Math.round(cy) - halfH;
    if (x0 < 0 || y0 < 0 || x0 + tw > TRACK_W || y0 + th > TRACK_H) {
      return null;
    }

    const patch = new Float32Array(tw * th);
    let sum = 0;
    let k = 0;
    for (let dy = 0; dy < th; dy += 1) {
      const rowOffset = (y0 + dy) * TRACK_W + x0;
      for (let dx = 0; dx < tw; dx += 1) {
        const val = gray[rowOffset + dx];
        patch[k] = val;
        sum += val;
        k += 1;
      }
    }
    const mean = sum / patch.length;
    let energy = 0;
    for (let i = 0; i < patch.length; i += 1) {
      const d = patch[i] - mean;
      patch[i] = d;
      energy += Math.abs(d);
    }
    return { patch, energy: energy / patch.length };
  }

  private createPatchModel(
    gray: Float32Array,
    targetX: number,
    targetY: number,
    rawW: number,
    rawH: number,
    minSize: number,
    maxSize: number
  ): PatchModel | null {
    const tw = Math.round(Math.max(minSize, Math.min(maxSize, rawW)));
    const th = Math.round(Math.max(minSize, Math.min(maxSize, rawH)));
    const halfW = Math.floor(tw / 2);
    const halfH = Math.floor(th / 2);
    const cx = Math.max(halfW, Math.min(TRACK_W - tw + halfW, targetX));
    const cy = Math.max(halfH, Math.min(TRACK_H - th + halfH, targetY));
    const built = this.buildPatch(gray, cx, cy, tw, th);
    if (!built) return null;
    return {
      tw,
      th,
      patch: built.patch,
      patchEnergy: built.energy,
      cx,
      cy,
      vx: 0,
      vy: 0,
      confidence: 1,
    };
  }

  /**
   * Re-seed both body and independent face templates from fresh Cloud Vision detections.
   */
  public seedFromDetections(
    sourceCanvas: HTMLCanvasElement,
    people: DetectedPerson[]
  ): void {
    const gray = this.sampleGray(sourceCanvas);
    if (!gray) return;

    const nextMap = new Map<number, PersonTemplate>();
    for (const p of people) {
      if (!p.box || p.box.length !== 4) continue;
      const [ymin, xmin, ymax, xmax] = p.box;
      const bx1 = (xmin / 1000) * TRACK_W;
      const by1 = (ymin / 1000) * TRACK_H;
      const bx2 = (xmax / 1000) * TRACK_W;
      const by2 = (ymax / 1000) * TRACK_H;
      const bw = bx2 - bx1;
      const bh = by2 - by1;
      if (bw < 6 || bh < 8) continue;

      const body = this.createPatchModel(
        gray,
        (bx1 + bx2) / 2,
        by1 + bh * 0.42,
        bw * 0.56,
        bh * 0.44,
        12,
        36
      );
      if (!body) continue;

      let face: PatchModel | null = null;
      if (p.faceBox && p.faceBox.length === 4) {
        const [fymin, fxmin, fymax, fxmax] = p.faceBox;
        const fx1 = (fxmin / 1000) * TRACK_W;
        const fy1 = (fymin / 1000) * TRACK_H;
        const fx2 = (fxmax / 1000) * TRACK_W;
        const fy2 = (fymax / 1000) * TRACK_H;
        const fw = fx2 - fx1;
        const fh = fy2 - fy1;
        if (fw >= 5 && fh >= 5) {
          face = this.createPatchModel(
            gray,
            (fx1 + fx2) / 2,
            (fy1 + fy2) / 2,
            fw * 1.1,
            fh * 1.1,
            10,
            30
          );
        }
      }

      nextMap.set(p.trackId, {
        trackId: p.trackId,
        body,
        face,
      });
    }

    this.templates = nextMap;
  }

  private searchBestShift(
    gray: Float32Array,
    tpl: PatchModel,
    startX: number,
    startY: number,
    radius: number,
    step: number
  ): { bestX: number; bestY: number; bestSad: number } {
    const { tw, th, patch } = tpl;
    const halfW = Math.floor(tw / 2);
    const halfH = Math.floor(th / 2);
    const minX = halfW;
    const maxX = TRACK_W - tw + halfW;
    const minY = halfH;
    const maxY = TRACK_H - th + halfH;

    let bestX = Math.max(minX, Math.min(maxX, Math.round(startX)));
    let bestY = Math.max(minY, Math.min(maxY, Math.round(startY)));
    let bestSad = Infinity;
    const stride = step > 1 ? 2 : 1;

    for (let dy = -radius; dy <= radius; dy += step) {
      const cy = Math.round(startY) + dy;
      if (cy < minY || cy > maxY) continue;
      const y0 = cy - halfH;

      for (let dx = -radius; dx <= radius; dx += step) {
        const cx = Math.round(startX) + dx;
        if (cx < minX || cx > maxX) continue;
        const x0 = cx - halfW;

        let mean = 0;
        let samples = 0;
        for (let py = 0; py < th; py += stride) {
          const row = (y0 + py) * TRACK_W + x0;
          for (let px = 0; px < tw; px += stride) {
            mean += gray[row + px];
            samples += 1;
          }
        }
        mean /= samples;

        let sad = 0;
        for (let py = 0; py < th; py += stride) {
          const row = (y0 + py) * TRACK_W + x0;
          const prow = py * tw;
          for (let px = 0; px < tw; px += stride) {
            const diff = gray[row + px] - mean - patch[prow + px];
            sad += diff < 0 ? -diff : diff;
          }
        }
        const normSad = sad / samples;
        const distPenalty = (Math.abs(cx - startX) + Math.abs(cy - startY)) * 0.09;
        const score = normSad + distPenalty;

        if (score < bestSad) {
          bestSad = score;
          bestX = cx;
          bestY = cy;
        }
      }
    }

    return { bestX, bestY, bestSad };
  }

  private stepModel(
    gray: Float32Array,
    model: PatchModel,
    coarseRadius: number,
    smooth: number,
    hintDx = 0,
    hintDy = 0
  ): { moveX: number; moveY: number; locked: boolean } {
    if (model.patchEnergy < 3.2) {
      return { moveX: 0, moveY: 0, locked: false };
    }

    const predX = model.cx + hintDx * 0.55 + model.vx * 0.35;
    const predY = model.cy + hintDy * 0.55 + model.vy * 0.35;

    const coarse = this.searchBestShift(gray, model, predX, predY, coarseRadius, 2);
    const fine = this.searchBestShift(gray, model, coarse.bestX, coarse.bestY, 2, 1);

    const maxAllowedSad = Math.max(20, model.patchEnergy * 1.42);
    if (!Number.isFinite(fine.bestSad) || fine.bestSad > maxAllowedSad) {
      model.vx *= 0.45;
      model.vy *= 0.45;
      model.confidence = Math.max(0.2, model.confidence - 0.05);
      return { moveX: 0, moveY: 0, locked: false };
    }

    const rawDx = fine.bestX - model.cx;
    const rawDy = fine.bestY - model.cy;
    if (Math.abs(rawDx) <= 0.45 && Math.abs(rawDy) <= 0.45) {
      model.vx *= 0.45;
      model.vy *= 0.45;
      return { moveX: 0, moveY: 0, locked: true };
    }

    const moveX = rawDx * smooth;
    const moveY = rawDy * smooth;
    model.cx += moveX;
    model.cy += moveY;
    model.vx = model.vx * 0.4 + moveX * 0.6;
    model.vy = model.vy * 0.4 + moveY * 0.6;
    model.confidence = Math.min(1, model.confidence + 0.03);

    // Gently adapt patch appearance during crisp locks for lighting/angle stability
    if (fine.bestSad < Math.max(10, model.patchEnergy * 0.65)) {
      const fresh = this.buildPatch(gray, model.cx, model.cy, model.tw, model.th);
      if (fresh && fresh.energy >= 3.2) {
        const blend = 0.07;
        for (let i = 0; i < model.patch.length; i += 1) {
          model.patch[i] = model.patch[i] * (1 - blend) + fresh.patch[i] * blend;
        }
        model.patchEnergy = model.patchEnergy * (1 - blend) + fresh.energy * blend;
      }
    }

    return { moveX, moveY, locked: true };
  }

  /**
   * Track each active person AND independently track their face box on every rendered frame.
   */
  public trackFrame(
    sourceCanvas: HTMLCanvasElement,
    currentPeople: DetectedPerson[]
  ): DetectedPerson[] {
    if (currentPeople.length === 0 || this.templates.size === 0) {
      return currentPeople;
    }
    const gray = this.sampleGray(sourceCanvas);
    if (!gray || !this.hasFrame) return currentPeople;

    return currentPeople.map((person) => {
      const tpl = this.templates.get(person.trackId);
      if (!tpl) return person;

      // 1. Track outer body frame smoothly
      const bodyMove = this.stepModel(gray, tpl.body, 16, 0.62);
      const bodyNormX = (bodyMove.moveX / TRACK_W) * 1000;
      const bodyNormY = (bodyMove.moveY / TRACK_H) * 1000;

      const bh = person.box[2] - person.box[0];
      const bw = person.box[3] - person.box[1];
      const ny1 = Math.max(0, Math.min(1000 - bh, person.box[0] + bodyNormY));
      const nx1 = Math.max(0, Math.min(1000 - bw, person.box[1] + bodyNormX));
      const nextBox = [
        Math.round(ny1),
        Math.round(nx1),
        Math.round(ny1 + bh),
        Math.round(nx1 + bw),
      ];
      const actualBodyDy = nextBox[0] - person.box[0];
      const actualBodyDx = nextBox[1] - person.box[1];

      // 2. Shift segmentation polygon with body
      const nextPolygon: [number, number][] =
        person.polygon && person.polygon.length >= 3
          ? person.polygon.map(([py, px]): [number, number] => [
              Math.max(0, Math.min(1000, py + actualBodyDy)),
              Math.max(0, Math.min(1000, px + actualBodyDx)),
            ])
          : person.polygon;

      // 3. Independently track the tight face box (using body motion as a hint)
      let nextFaceBox = person.faceBox;
      if (person.faceBox && person.faceBox.length === 4) {
        const fh = person.faceBox[2] - person.faceBox[0];
        const fw = person.faceBox[3] - person.faceBox[1];
        let faceDx = actualBodyDx;
        let faceDy = actualBodyDy;

        if (tpl.face) {
          const faceMove = this.stepModel(
            gray,
            tpl.face,
            10,
            0.7,
            bodyMove.moveX,
            bodyMove.moveY
          );
          if (faceMove.locked) {
            faceDx = (faceMove.moveX / TRACK_W) * 1000;
            faceDy = (faceMove.moveY / TRACK_H) * 1000;
          } else {
            // Keep face anchor moving passively with body when temporarily occluded
            tpl.face.cx = Math.max(0, Math.min(TRACK_W - 1, tpl.face.cx + bodyMove.moveX));
            tpl.face.cy = Math.max(0, Math.min(TRACK_H - 1, tpl.face.cy + bodyMove.moveY));
          }
        }

        // Clamp face tightly inside the moving body box so it never detaches onto background
        const fy1 = Math.max(nextBox[0], Math.min(nextBox[2] - fh, person.faceBox[0] + faceDy));
        const fx1 = Math.max(nextBox[1], Math.min(nextBox[3] - fw, person.faceBox[1] + faceDx));
        nextFaceBox = [
          Math.round(fy1),
          Math.round(fx1),
          Math.round(fy1 + fh),
          Math.round(fx1 + fw),
        ];
      }

      return {
        ...person,
        box: nextBox,
        faceBox: nextFaceBox,
        polygon: nextPolygon,
      };
    });
  }
}
