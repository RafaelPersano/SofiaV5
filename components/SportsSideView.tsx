import React, { useEffect, useId, useRef, useState } from 'react';
import type { AvatarConfig, FitnessLevel, SportsExerciseId } from '../types.ts';
import {
  DEFAULT_SPORTS_TRAINER_CONFIG,
  SPORTS_EXERCISE_MAP,
  buildWorkoutPlan,
  getExerciseDumbbellScale,
  getExerciseWeightLabel,
  headScaleToSideHeadScale,
} from '../utils/sportsRepertoire.ts';

interface SportsSideViewProps {
  config: AvatarConfig;
  resolvedExerciseId?: SportsExerciseId | null;
  sportsPhase?: 'awaiting-level' | 'prep' | 'active' | 'rest';
  setNumber?: number;
  totalSets?: number;
  repNumber?: number;
  targetReps?: number;
  intensity?: number;
  sportsSyncStartMsRef?: React.MutableRefObject<number>;
  className?: string;
  compact?: boolean;
}

interface Pt {
  x: number;
  y: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function parseHexRgb(hex: string): [number, number, number] | null {
  const m = hex.trim().replace('#', '');
  if (m.length === 3) {
    return [
      parseInt(m[0] + m[0], 16),
      parseInt(m[1] + m[1], 16),
      parseInt(m[2] + m[2], 16),
    ];
  }
  if (m.length !== 6) return null;
  const r = parseInt(m.slice(0, 2), 16);
  const g = parseInt(m.slice(2, 4), 16);
  const b = parseInt(m.slice(4, 6), 16);
  if ([r, g, b].some(Number.isNaN)) return null;
  return [r, g, b];
}

function shadeHex(hex: string, delta: number): string {
  const rgb = parseHexRgb(hex);
  if (!rgb) return hex;
  const [r, g, b] = rgb;
  return `rgb(${Math.round(clamp(r + delta, 0, 255))}, ${Math.round(clamp(g + delta, 0, 255))}, ${Math.round(clamp(b + delta, 0, 255))})`;
}

function mixHex(hexA: string, hexB: string, t: number): string {
  const a = parseHexRgb(hexA);
  const b = parseHexRgb(hexB);
  if (!a || !b) return hexA;
  return `rgb(${Math.round(lerp(a[0], b[0], t))}, ${Math.round(lerp(a[1], b[1], t))}, ${Math.round(lerp(a[2], b[2], t))})`;
}

function rgbaHex(hex: string, alpha: number): string {
  const rgb = parseHexRgb(hex);
  if (!rgb) return hex;
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}

/**
 * Exact 2-bone analytical IK in sagittal (side-profile) plane.
 * bendDir = +1 bends knee FORWARD (+X, facing right); -1 bends elbow BACKWARD (-X).
 */
function solve2BoneIK(
  root: Pt,
  target: Pt,
  L1: number,
  L2: number,
  bendDir: 1 | -1
): { joint: Pt; end: Pt } {
  const dx = target.x - root.x;
  const dy = target.y - root.y;
  const maxR = L1 + L2 - 1.5;
  const minR = Math.abs(L1 - L2) + 2;
  const rawD = Math.hypot(dx, dy);
  const d = clamp(rawD, minR, maxR);
  const inv = rawD > 0.001 ? 1 / rawD : 1;
  const ux = dx * inv;
  const uy = dy * inv;
  const end = { x: root.x + ux * d, y: root.y + uy * d };
  const a = (L1 * L1 - L2 * L2 + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, L1 * L1 - a * a));
  const px = uy * bendDir;
  const py = -ux * bendDir;
  return {
    joint: { x: root.x + ux * a + px * h, y: root.y + uy * a + py * h },
    end,
  };
}

/**
 * Builds a sculpted anatomical limb segment SVG path between p0 and p1
 * with smooth rounded caps and asymmetric muscle contour bulges.
 * frontBulge pushes out toward the limb's right/anterior normal (facing +X when pointing down);
 * backBulge pushes out toward the limb's left/posterior normal.
 */
function buildLimbGeometry(
  p0: Pt,
  p1: Pt,
  r0: number,
  r1: number,
  frontBulge: number,
  backBulge: number,
  bellyT = 0.36
): { path: string; highlightPath: string; shadowPath: string } {
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const len = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / len;
  const uy = dy / len;
  // Normal pointing toward +X (front) when limb points downward (ux=0, uy=1)
  const nx = uy;
  const ny = -ux;

  const f0 = { x: p0.x + nx * r0, y: p0.y + ny * r0 };
  const b0 = { x: p0.x - nx * r0, y: p0.y - ny * r0 };
  const f1 = { x: p1.x + nx * r1, y: p1.y + ny * r1 };
  const b1 = { x: p1.x - nx * r1, y: p1.y - ny * r1 };

  const fm1 = {
    x: p0.x + ux * len * bellyT + nx * (lerp(r0, r1, bellyT) + frontBulge),
    y: p0.y + uy * len * bellyT + ny * (lerp(r0, r1, bellyT) + frontBulge),
  };
  const fm2 = {
    x: p0.x + ux * len * 0.72 + nx * (lerp(r0, r1, 0.72) + frontBulge * 0.3),
    y: p0.y + uy * len * 0.72 + ny * (lerp(r0, r1, 0.72) + frontBulge * 0.3),
  };

  const bm1 = {
    x: p0.x + ux * len * (bellyT + 0.04) - nx * (lerp(r0, r1, bellyT + 0.04) + backBulge),
    y: p0.y + uy * len * (bellyT + 0.04) - ny * (lerp(r0, r1, bellyT + 0.04) + backBulge),
  };
  const bm2 = {
    x: p0.x + ux * len * 0.74 - nx * (lerp(r0, r1, 0.74) + backBulge * 0.25),
    y: p0.y + uy * len * 0.74 - ny * (lerp(r0, r1, 0.74) + backBulge * 0.25),
  };

  const cap0 = { x: p0.x - ux * (r0 * 0.88), y: p0.y - uy * (r0 * 0.88) };
  const cap1 = { x: p1.x + ux * (r1 * 0.82), y: p1.y + uy * (r1 * 0.82) };

  const f = (n: number) => n.toFixed(1);
  const path = [
    `M ${f(b0.x)},${f(b0.y)}`,
    `Q ${f(cap0.x - nx * r0 * 0.45)},${f(cap0.y - ny * r0 * 0.45)} ${f(cap0.x)},${f(cap0.y)}`,
    `Q ${f(cap0.x + nx * r0 * 0.45)},${f(cap0.y + ny * r0 * 0.45)} ${f(f0.x)},${f(f0.y)}`,
    `C ${f(fm1.x)},${f(fm1.y)} ${f(fm2.x)},${f(fm2.y)} ${f(f1.x)},${f(f1.y)}`,
    `Q ${f(cap1.x + nx * r1 * 0.45)},${f(cap1.y + ny * r1 * 0.45)} ${f(cap1.x)},${f(cap1.y)}`,
    `Q ${f(cap1.x - nx * r1 * 0.45)},${f(cap1.y - ny * r1 * 0.45)} ${f(b1.x)},${f(b1.y)}`,
    `C ${f(bm2.x)},${f(bm2.y)} ${f(bm1.x)},${f(bm1.y)} ${f(b0.x)},${f(b0.y)}`,
    'Z',
  ].join(' ');

  const hlStart = {
    x: p0.x + ux * len * 0.14 + nx * (r0 * 0.48),
    y: p0.y + uy * len * 0.14 + ny * (r0 * 0.48),
  };
  const hlMid = {
    x: p0.x + ux * len * 0.46 + nx * (lerp(r0, r1, 0.46) * 0.56 + frontBulge * 0.42),
    y: p0.y + uy * len * 0.46 + ny * (lerp(r0, r1, 0.46) * 0.56 + frontBulge * 0.42),
  };
  const hlEnd = {
    x: p0.x + ux * len * 0.84 + nx * (r1 * 0.36),
    y: p0.y + uy * len * 0.84 + ny * (r1 * 0.36),
  };
  const highlightPath = `M ${f(hlStart.x)},${f(hlStart.y)} Q ${f(hlMid.x)},${f(hlMid.y)} ${f(hlEnd.x)},${f(hlEnd.y)}`;

  const shStart = {
    x: p0.x + ux * len * 0.16 - nx * (r0 * 0.52),
    y: p0.y + uy * len * 0.16 - ny * (r0 * 0.52),
  };
  const shMid = {
    x: p0.x + ux * len * 0.48 - nx * (lerp(r0, r1, 0.48) * 0.58 + backBulge * 0.42),
    y: p0.y + uy * len * 0.48 - ny * (lerp(r0, r1, 0.48) * 0.58 + backBulge * 0.42),
  };
  const shEnd = {
    x: p0.x + ux * len * 0.84 - nx * (r1 * 0.38),
    y: p0.y + uy * len * 0.84 - ny * (r1 * 0.38),
  };
  const shadowPath = `M ${f(shStart.x)},${f(shStart.y)} Q ${f(shMid.x)},${f(shMid.y)} ${f(shEnd.x)},${f(shEnd.y)}`;

  return { path, highlightPath, shadowPath };
}

interface SidePose {
  hip: Pt;
  torsoAngleDeg: number; // + = leaning forward (+X, facing right)
  headPitchDeg: number;
  nearFoot: Pt;
  farFoot: Pt;
  nearHeelLift: number; // 0..1
  farHeelLift: number; // 0..1
  nearHand: Pt;
  farHand: Pt;
  nearElbowFwd: boolean;
  farElbowFwd: boolean;
  nearArmBendOverride?: 1 | -1;
  farArmBendOverride?: 1 | -1;
  armLengthScale?: number; // 0.3..1.0 lateral foreshortening when arms sweep straight out sideways
  nearShoulderOffset: Pt;
  farShoulderOffset: Pt;
  airGap: number;
  phaseLabel: string;
  fistMode?: boolean;
  hairBounce?: number;
  torsoTwist?: number; // -1..1 apparent thoracic rotation for side-view twist cues
  breath?: number; // -1..1 subtle respiratory chest expansion
}

const FLOOR_Y = 491;
// Matched 1:1 to Face.tsx full-body proportions (Front viewBox 1114 -> Side viewBox 574 at default avatarHeight 0.95)
const THIGH_L = 114;
const SHIN_L = 98;
const TORSO_L = 104;
const UPPER_ARM_L = 52;
const FORE_ARM_L = 54;
const BASE_HIP_Y = FLOOR_Y - (THIGH_L + SHIN_L) - 12; // 267 (exact ankle flush with FLOOR_Y - 12)

function computeSidePose(
  exId: SportsExerciseId,
  elapsedSec: number,
  tempoScale: number,
  intensity = 0.55
): SidePose {
  const def = SPORTS_EXERCISE_MAP[exId] ?? SPORTS_EXERCISE_MAP.squat;
  const speed = clamp(tempoScale, 0.55, 1.65);
  const cycle = Math.max(0.75, def.cycleSec / speed);
  const ph = (((elapsedSec % cycle) + cycle) % cycle) / cycle;
  const wave = Math.sin(ph * Math.PI * 2);
  const posWave = 0.5 - 0.5 * Math.cos(ph * Math.PI * 2);
  const sideFlip = wave >= 0 ? 1 : -1;

  const base: SidePose = {
    hip: { x: 168, y: BASE_HIP_Y },
    torsoAngleDeg: 2,
    headPitchDeg: 0,
    nearFoot: { x: 172, y: FLOOR_Y - 12 },
    farFoot: { x: 164, y: FLOOR_Y - 12 },
    nearHeelLift: 0,
    farHeelLift: 0,
    nearHand: { x: 174, y: BASE_HIP_Y + 12 },
    farHand: { x: 168, y: BASE_HIP_Y + 12 },
    nearElbowFwd: false,
    farElbowFwd: false,
    nearShoulderOffset: { x: 0, y: 0 },
    farShoulderOffset: { x: 0, y: 0 },
    airGap: 0,
    phaseLabel: 'Postura neutra',
    fistMode: Boolean(def.usesDumbbells),
    hairBounce: wave * 2.5,
    torsoTwist: 0,
  };

  switch (exId) {
    case 'squat': {
      const d = Math.pow(posWave, 1.08);
      base.hip = { x: 168 - d * 44, y: BASE_HIP_Y + d * 68 };
      base.torsoAngleDeg = 4 + d * 26;
      base.headPitchDeg = -d * 14;
      base.nearFoot = { x: 178, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      const tRad = (base.torsoAngleDeg * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      const fwdReach = UPPER_ARM_L + FORE_ARM_L - 10;
      base.nearHand = { x: lerp(174, shX + fwdReach, d), y: lerp(BASE_HIP_Y + 6, shY + 12, d) };
      base.farHand = { x: lerp(170, shX + fwdReach - 4, d), y: lerp(BASE_HIP_Y + 4, shY + 10, d) };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = d * 12;
      base.phaseLabel = d > 0.72 ? 'Quadril atrás · Paralelo' : ph < 0.5 ? 'Descendo' : 'Empurre o chão';
      break;
    }

    case 'dumbbell-squat': {
      const d = Math.pow(posWave, 1.08);
      base.hip = { x: 165 - d * 40, y: BASE_HIP_Y + 10 + d * 58 };
      base.torsoAngleDeg = 5 + d * 22;
      base.headPitchDeg = -d * 12;
      base.nearFoot = { x: 180, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      const tRad = (base.torsoAngleDeg * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      // High front-rack position: dumbbells held cleanly at shoulder height with elbows tucked down (bendDir=-1)
      base.nearHand = { x: shX + 20, y: shY + 4 };
      base.farHand = { x: shX + 26, y: shY + 1 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = d * 11;
      base.phaseLabel = d > 0.72 ? 'Coluna reta c/ peso' : ph < 0.5 ? 'Descendo' : 'Subindo firme';
      break;
    }

    case 'lunge': {
      const d = Math.abs(wave);
      const nearIsFront = sideFlip > 0;
      base.hip = { x: 168, y: BASE_HIP_Y + d * 56 };
      base.torsoAngleDeg = 4 + d * 5;
      base.nearFoot = nearIsFront
        ? { x: 170 + d * 68, y: FLOOR_Y - 12 }
        : { x: 166 - d * 74, y: FLOOR_Y - 12 };
      base.farFoot = nearIsFront
        ? { x: 166 - d * 74, y: FLOOR_Y - 12 }
        : { x: 170 + d * 68, y: FLOOR_Y - 12 };
      base.nearHeelLift = nearIsFront ? 0 : d * 0.92;
      base.farHeelLift = nearIsFront ? d * 0.92 : 0;
      base.nearHand = { x: 174 + (nearIsFront ? -d * 28 : d * 32), y: base.hip.y - 10 + (nearIsFront ? 10 : -8) };
      base.farHand = { x: 168 + (nearIsFront ? d * 32 : -d * 28), y: base.hip.y - 10 + (nearIsFront ? -8 : 10) };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = d * 9;
      base.phaseLabel = d > 0.55 ? '90° nos dois joelhos' : 'Alternando base';
      break;
    }

    case 'jumping-jacks': {
      const open = posWave;
      const theta = open * Math.PI;
      const wideSweep = Math.sin(theta);
      const air = open * 20 + wideSweep * 14;
      base.airGap = air;
      base.hip = { x: 168, y: BASE_HIP_Y - air };
      base.torsoAngleDeg = 2 - open * 2;
      base.nearFoot = { x: 172 + open * 15, y: FLOOR_Y - 12 - air };
      base.farFoot = { x: 164 - open * 15, y: FLOOR_Y - 12 - air };
      base.nearHeelLift = open * 0.55;
      base.farHeelLift = open * 0.55;
      const shY = base.hip.y - TORSO_L + 8;
      // Arms travel out laterally (perpendicular to side view), so foreshorten arm length smoothly at T-pose
      // and keep both arms on the SAME continuous bendDir (-1) with zero flip/break at open = 0.5.
      const armAng = lerp(Math.PI * 0.5, -Math.PI * 0.5, open);
      const armScale = 1 - wideSweep * 0.70;
      const reach = (UPPER_ARM_L + FORE_ARM_L - 3) * armScale;
      const fwdCurve = wideSweep * 14;
      base.armLengthScale = armScale;
      base.nearHand = { x: 168 + fwdCurve, y: shY + Math.sin(armAng) * reach };
      base.farHand = { x: 174 + fwdCurve * 0.9, y: shY + Math.sin(armAng) * reach + 1.5 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = wideSweep * 18 + open * 6;
      base.phaseLabel = open > 0.76 ? 'Palmas no alto!' : open < 0.20 ? 'Fecha junto' : 'Abrindo braços!';
      break;
    }

    case 'overhead-press': {
      const press = posWave;
      base.hip = { x: 164, y: BASE_HIP_Y + 10 };
      base.nearFoot = { x: 178, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      base.torsoAngleDeg = 4;
      const tRad = (4 * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      const reach = UPPER_ARM_L + FORE_ARM_L - 4;
      base.headPitchDeg = -press * 5;
      base.nearHand = { x: shX + (1 - press) * 18, y: lerp(shY - 6, shY - reach, press) };
      base.farHand = { x: shX + 6 + (1 - press) * 16, y: lerp(shY - 4, shY - reach + 3, press) };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = Math.sin(ph * Math.PI * 2) * 5.5;
      base.phaseLabel = press > 0.7 ? 'Alinhado acima da cabeça' : 'Empurro vertical';
      break;
    }

    case 'lateral-raise': {
      const lift = posWave;
      base.hip = { x: 164, y: BASE_HIP_Y + 10 };
      base.nearFoot = { x: 178, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      const tRad = (5 * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      base.torsoAngleDeg = 5;
      // Arms abduct sideways in the scapular plane (slightly forward), so foreshorten smoothly
      // and lock bendDir (-1) to prevent the elbow from snapping backward into a sharp "V".
      const armScale = lerp(1.0, 0.34, Math.sin(lift * Math.PI * 0.5));
      const reach = (UPPER_ARM_L + FORE_ARM_L - 6) * armScale;
      const armAng = lerp(Math.PI * 0.5, 0.08, lift);
      base.armLengthScale = armScale;
      base.nearHand = { x: shX + Math.cos(armAng) * reach + lift * 4, y: shY + Math.sin(armAng) * reach };
      base.farHand = { x: shX + 5 + Math.cos(armAng) * reach + lift * 4, y: shY + Math.sin(armAng) * reach - 1 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = Math.sin(ph * Math.PI * 2) * 5.0;
      base.phaseLabel = lift > 0.72 ? 'Linha dos ombros' : 'Elevação lateral';
      break;
    }

    case 'front-raise': {
      const nearLift = Math.pow(Math.max(0, wave), 0.85);
      const farLift = Math.pow(Math.max(0, -wave), 0.85);
      base.hip = { x: 164, y: BASE_HIP_Y + 10 };
      base.nearFoot = { x: 178, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      const tRad = (5 * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      const reach = UPPER_ARM_L + FORE_ARM_L - 6;
      const nAng = lerp(Math.PI * 0.44, 0.06, nearLift);
      const fAng = lerp(Math.PI * 0.44, 0.06, farLift);
      base.torsoAngleDeg = 5;
      base.nearHand = { x: shX + Math.cos(nAng) * reach, y: shY + Math.sin(nAng) * reach };
      base.farHand = { x: shX + 6 + Math.cos(fAng) * reach, y: shY + Math.sin(fAng) * reach };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = (nearLift - farLift) * 5.0;
      base.phaseLabel = nearLift > 0.25 || farLift > 0.25 ? 'Braço reto à frente' : 'Tronco imóvel';
      break;
    }

    case 'bicep-curl': {
      const nearCurl = Math.max(0, wave);
      const farCurl = Math.max(0, -wave);
      base.hip = { x: 164, y: BASE_HIP_Y + 10 };
      base.nearFoot = { x: 178, y: FLOOR_Y - 12 };
      base.farFoot = { x: 166, y: FLOOR_Y - 12 };
      base.torsoAngleDeg = 4;
      const tRad = (4 * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      const elY = shY + UPPER_ARM_L;
      const nAng = lerp(Math.PI * 0.5, -Math.PI * 0.34, nearCurl);
      const fAng = lerp(Math.PI * 0.5, -Math.PI * 0.34, farCurl);
      base.nearHand = { x: shX + Math.cos(nAng) * FORE_ARM_L, y: elY + Math.sin(nAng) * FORE_ARM_L };
      base.farHand = { x: shX + 6 + Math.cos(fAng) * FORE_ARM_L, y: elY + Math.sin(fAng) * FORE_ARM_L };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = (nearCurl - farCurl) * 4.5;
      base.phaseLabel = nearCurl > 0.25 || farCurl > 0.25 ? 'Cotovelo fixo no tronco' : 'Descida controlada';
      break;
    }

    case 'high-knees': {
      const nearUp = Math.max(0, wave);
      const farUp = Math.max(0, -wave);
      const air = Math.abs(wave) * 16;
      base.airGap = air;
      base.hip = { x: 168, y: BASE_HIP_Y - air };
      base.torsoAngleDeg = 8;
      base.nearFoot = nearUp > 0.02
        ? { x: 172 + nearUp * 78, y: FLOOR_Y - 12 - air - nearUp * 112 }
        : { x: 170 - farUp * 10, y: FLOOR_Y - 12 - air };
      base.farFoot = farUp > 0.02
        ? { x: 167 + farUp * 78, y: FLOOR_Y - 12 - air - farUp * 112 }
        : { x: 166 - nearUp * 10, y: FLOOR_Y - 12 - air };
      base.nearHeelLift = nearUp * 0.8 + 0.15;
      base.farHeelLift = farUp * 0.8 + 0.15;
      const tRad = (8 * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      base.nearHand = { x: shX + (farUp - nearUp) * 44, y: shY + 52 - farUp * 20 };
      base.farHand = { x: shX + 5 + (nearUp - farUp) * 44, y: shY + 52 - nearUp * 20 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = Math.abs(wave) * 18;
      base.phaseLabel = 'Joelho a 90° · Tronco alto';
      break;
    }

    case 'boxing-guard': {
      const jab = Math.pow(Math.max(0, Math.sin(ph * Math.PI * 2)), 1.35);
      const cross = Math.pow(Math.max(0, Math.sin((ph + 0.5) * Math.PI * 2)), 1.35);
      const bounce = Math.abs(Math.sin(ph * Math.PI * 4)) * 4.5;
      base.hip = { x: 152, y: BASE_HIP_Y + 18 - bounce };
      base.torsoAngleDeg = 10 + (jab + cross) * 8;
      const tRad = (base.torsoAngleDeg * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      base.nearFoot = { x: 184, y: FLOOR_Y - 12 };
      base.farFoot = { x: 126, y: FLOOR_Y - 12 };
      base.farHeelLift = 0.45 + cross * 0.35;
      // Relaxed lowered shoulders driving forward into long, snapping straight jabs/crosses
      base.nearShoulderOffset = { x: jab * 11, y: 8 - jab * 2 };
      base.farShoulderOffset = { x: cross * 11, y: 8 - cross * 2 };
      const reach = UPPER_ARM_L + FORE_ARM_L - 2.5;
      base.nearHand = {
        x: lerp(shX + 20, shX + 11 + reach * 0.99, jab),
        y: lerp(shY + 18, shY + 10, jab),
      };
      base.farHand = {
        x: lerp(shX + 14, shX + 11 + reach * 0.99, cross),
        y: lerp(shY + 16, shY + 9, cross),
      };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.fistMode = true;
      base.torsoTwist = (jab - cross) * 0.62;
      base.hairBounce = (jab + cross) * 10;
      base.phaseLabel = jab > 0.32 ? 'Jab longo!' : cross > 0.32 ? 'Direto longo!' : 'Guarda relaxada';
      break;
    }

    case 'calf-raise': {
      const rise = Math.pow(posWave, 0.85);
      // Pin the rotated outsole toe tip (29.0, 12.6) strictly flush with FLOOR_Y = 491
      const rotRad = (rise * 36 * Math.PI) / 180;
      const toeFloorDy = 29.0 * Math.sin(rotRad) + 12.6 * Math.cos(rotRad);
      const ankleY = FLOOR_Y - toeFloorDy;
      const ankleLift = Math.max(0, (FLOOR_Y - 12.6) - ankleY);
      base.hip = { x: 168, y: BASE_HIP_Y - ankleLift };
      base.nearFoot = { x: 174, y: ankleY };
      base.farFoot = { x: 166, y: ankleY };
      base.nearHeelLift = rise * 1.0;
      base.farHeelLift = rise * 1.0;
      base.nearHand = { x: 174, y: base.hip.y + 6 };
      base.farHand = { x: 170, y: base.hip.y + 4 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = rise * 6.5;
      base.phaseLabel = rise > 0.7 ? 'Calcanhar bem alto!' : 'Subindo na ponta';
      break;
    }

    case 'shoulder-rolls': {
      // Avatar faces right (+X): far = LEFT shoulder, near = RIGHT shoulder.
      // Sync 1:1 with front view: LEFT shoulder rolls first half, RIGHT shoulder rolls second half.
      const leftActive = ph < 0.5;
      const fP = leftActive ? clamp(ph * 2, 0, 1) : 0;
      const nP = !leftActive ? clamp((ph - 0.5) * 2, 0, 1) : 0;
      const fX = leftActive ? Math.sin(fP * Math.PI * 2) : 0;
      const fLift = leftActive ? (1 - Math.cos(fP * Math.PI * 2)) * 0.5 : 0;
      const nX = !leftActive ? Math.sin(nP * Math.PI * 2) : 0;
      const nLift = !leftActive ? (1 - Math.cos(nP * Math.PI * 2)) * 0.5 : 0;
      base.nearShoulderOffset = { x: nX * 10, y: -nLift * 12 };
      base.farShoulderOffset = { x: fX * 10, y: -fLift * 12 };
      base.torsoTwist = (nX - fX) * 0.35;
      base.nearHand = { x: 172 + nX * 10, y: base.hip.y + 6 - nLift * 16 };
      base.farHand = { x: 168 + fX * 10, y: base.hip.y + 4 - fLift * 16 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = (nX - fX) * 5;
      base.phaseLabel = leftActive ? 'Rolando ombro esquerdo' : 'Rolando ombro direito';
      break;
    }

    case 'trunk-twist': {
      const tw = Math.sin(ph * Math.PI * 2);
      base.torsoAngleDeg = tw * 5;
      base.torsoTwist = tw;
      const tRad = (base.torsoAngleDeg * Math.PI) / 180;
      const shX = base.hip.x + Math.sin(tRad) * (TORSO_L - 8);
      const shY = base.hip.y - Math.cos(tRad) * (TORSO_L - 8);
      base.nearShoulderOffset = { x: tw * 18, y: Math.abs(tw) * 1.5 };
      base.farShoulderOffset = { x: -tw * 18, y: -Math.abs(tw) * 1.0 };
      // Guard hands swing smoothly along a waist/chest arc with elbows tucked low (bendDir=-1, zero flip/break)
      base.nearHand = { x: shX + 26 + tw * 34, y: shY + 48 + tw * 2 };
      base.farHand = { x: shX + 22 - tw * 30, y: shY + 45 - tw * 2 };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = -tw * 16;
      base.phaseLabel = tw > 0.25 ? 'Tronco à frente →' : tw < -0.25 ? '← Tronco girando' : 'Centro firme';
      break;
    }

    case 'side-stretch': {
      // Avatar faces right (+X): far arm = anatomical LEFT, near arm = anatomical RIGHT.
      // Matches front view cycle exactly (wave > 0 raises LEFT arm, wave < 0 raises RIGHT arm).
      const farUp = Math.pow(Math.max(0, wave), 0.78);
      const nearUp = Math.pow(Math.max(0, -wave), 0.78);
      const shX = base.hip.x;
      const shY = base.hip.y - (TORSO_L - 8);
      const reach = UPPER_ARM_L + FORE_ARM_L - 4;
      const nAng = lerp(Math.PI * 0.5, -Math.PI * 0.5, nearUp);
      const fAng = lerp(Math.PI * 0.5, -Math.PI * 0.5, farUp);
      base.torsoAngleDeg = 0;
      // Smooth forward-to-overhead arc keeps arm extended past the shoulder socket with zero flip
      base.nearHand = {
        x: shX + Math.cos(nAng) * reach * 0.90,
        y: shY + Math.sin(nAng) * reach,
      };
      base.farHand = {
        x: shX + 5 + Math.cos(fAng) * reach * 0.90,
        y: shY + Math.sin(fAng) * reach,
      };
      base.nearElbowFwd = false;
      base.farElbowFwd = false;
      base.nearArmBendOverride = -1;
      base.farArmBendOverride = -1;
      base.hairBounce = (farUp - nearUp) * 6.5;
      base.phaseLabel = farUp > 0.25 ? 'Braço esquerdo reto ↑' : nearUp > 0.25 ? 'Braço direito reto ↑' : 'Alternando braços';
      break;
    }
  }

  // Intensity-driven organic breathing & living micro-movements:
  // Higher workout intensity => visibly faster & deeper chest/ribcage rise, shoulder heave,
  // head breath nod, and subtle grounded balance/weight shifting between both legs.
  const effInt = clamp(intensity, 0.22, 1.0);
  const breathFreq = 1.85 + effInt * 2.45; // ~0.30 Hz calm -> ~0.68 Hz intense cardio
  const breathAmp = 1.0 + effInt * 1.45;
  const breath = Math.sin(elapsedSec * breathFreq);
  const breathLift = breath * 2.1 * breathAmp;
  const swayFreq = 0.88 + effInt * 0.42;
  const swayAmp = 0.9 + effInt * 0.72;
  const swayX = (Math.sin(elapsedSec * swayFreq) * 2.1 + Math.sin(elapsedSec * 1.92) * 0.6) * swayAmp;
  const swayY = Math.cos(elapsedSec * 1.32) * 1.15 * swayAmp;
  const isGrounded = base.airGap < 2;
  base.breath = breath;
  if (isGrounded) {
    base.hip.x += swayX;
    base.hip.y += swayY + breathLift * 0.30;
    base.torsoAngleDeg += Math.sin(elapsedSec * swayFreq) * (0.9 + effInt * 0.65) + breath * (0.55 + effInt * 1.05);
    base.nearHeelLift = clamp(base.nearHeelLift + Math.max(0, Math.sin(elapsedSec * swayFreq)) * (0.04 + effInt * 0.04), 0, 1);
    base.farHeelLift = clamp(base.farHeelLift + Math.max(0, -Math.sin(elapsedSec * swayFreq)) * (0.04 + effInt * 0.04), 0, 1);
  }
  base.headPitchDeg -= breath * (0.9 + effInt * 1.5);
  base.nearShoulderOffset.y -= breathLift * 0.82;
  base.farShoulderOffset.y -= breathLift * 0.82;
  base.nearHand.x += Math.sin(elapsedSec * 1.18) * (1.0 + effInt * 1.2);
  base.nearHand.y -= breathLift * 0.65;
  base.farHand.x += Math.sin(elapsedSec * 1.18 + 0.6) * (0.9 + effInt * 1.0);
  base.farHand.y -= breathLift * 0.65;

  return base;
}

function computeRestSidePose(
  elapsedSec: number,
  phase: 'awaiting-level' | 'prep' | 'rest',
  intensity = 0.35
): SidePose {
  const effInt = clamp(intensity, 0.24, 0.96);
  const breathFreq = phase === 'rest' ? 2.1 + effInt * 2.2 : 1.75 + effInt * 0.85;
  const breathAmp = phase === 'rest' ? 1.15 + effInt * 1.55 : 0.95 + effInt * 0.65;
  const breath = Math.sin(elapsedSec * breathFreq);
  const breathLift = breath * 2.2 * breathAmp;
  const swayFreq = phase === 'rest' ? 1.02 + effInt * 0.35 : 0.88;
  const swayAmp = phase === 'rest' ? 1.05 + effInt * 0.72 : 0.92;
  const swayX = (Math.sin(elapsedSec * swayFreq) * 2.4 + Math.sin(elapsedSec * 2.1) * 0.6) * swayAmp;
  const swayY = Math.cos(elapsedSec * 1.45) * 1.25 * swayAmp;
  const armSway = Math.sin(elapsedSec * 1.12) * (2.0 + effInt * 2.6);

  // Calm natural standing rest on side view: arms hang relaxed beside hips (no forward pointing)
  const phaseLabel =
    phase === 'awaiting-level'
      ? 'Escolha seu nível'
      : phase === 'prep'
        ? 'Preparando posição...'
        : 'Recuperando o fôlego';

  const hipX = 166 + swayX;
  const hipY = BASE_HIP_Y + 3 + swayY + breath * (0.5 + effInt * 0.9);
  const torsoDeg =
    2.2 + Math.sin(elapsedSec * swayFreq) * (1.2 + effInt * 0.9) + breath * (0.6 + effInt * 1.25);

  const nearHandX = 172 + armSway;
  const nearHandY = hipY + 9 - breathLift * 0.65;
  const farHandX = 166 - armSway * 0.7;
  const farHandY = hipY + 7 - breathLift * 0.65;

  return {
    hip: { x: hipX, y: hipY },
    torsoAngleDeg: torsoDeg,
    headPitchDeg: -breath * (1.0 + effInt * 1.75) + Math.sin(elapsedSec * 0.68) * 1.0,
    nearFoot: { x: 176, y: FLOOR_Y - 12 },
    farFoot: { x: 166, y: FLOOR_Y - 12 },
    nearHeelLift: Math.max(0, Math.sin(elapsedSec * swayFreq)) * (0.045 + effInt * 0.045),
    farHeelLift: Math.max(0, -Math.sin(elapsedSec * swayFreq)) * (0.045 + effInt * 0.045),
    nearHand: { x: nearHandX, y: nearHandY },
    farHand: { x: farHandX, y: farHandY },
    nearElbowFwd: false,
    farElbowFwd: false,
    nearArmBendOverride: -1,
    farArmBendOverride: -1,
    nearShoulderOffset: { x: Math.sin(elapsedSec * 0.72) * 0.9, y: -breathLift * 0.85 },
    farShoulderOffset: { x: Math.sin(elapsedSec * 0.72) * 0.9, y: -breathLift * 0.85 },
    airGap: 0,
    phaseLabel,
    fistMode: false,
    hairBounce: Math.sin(elapsedSec * 1.38) * (2.2 + effInt * 2.2),
    torsoTwist: Math.sin(elapsedSec * 0.64) * (0.05 + effInt * 0.04),
    breath,
  };
}

const SportsSideView: React.FC<SportsSideViewProps> = ({
  config,
  resolvedExerciseId,
  sportsPhase = 'active',
  setNumber,
  totalSets,
  repNumber,
  targetReps,
  intensity = 0.48,
  sportsSyncStartMsRef,
  className = '',
  compact = false,
}) => {
  const uid = useId().replace(/:/g, '');
  const stCfg = { ...DEFAULT_SPORTS_TRAINER_CONFIG, ...(config.sportsTrainerConfig ?? {}) };
  const startedAtRef = useRef<number>(0);
  const autoIdxRef = useRef<number>(0);
  const autoSwitchRef = useRef<number>(0);
  const lastKeyRef = useRef<string>('');
  const resolvedPropRef = useRef<SportsExerciseId | null | undefined>(resolvedExerciseId);
  resolvedPropRef.current = resolvedExerciseId;
  const hairSpringRef = useRef({
    angle: 0,
    vel: 0,
    prevHipY: BASE_HIP_Y,
    prevHipX: 168,
    prevHandY: BASE_HIP_Y + 4,
    prevTorsoDeg: 0,
    prevTwist: 0,
    lastNow: 0,
  });
  const [tick, setTick] = useState<{ elapsed: number; exId: SportsExerciseId; hairDynDeg: number }>({
    elapsed: 0,
    exId:
      resolvedExerciseId && resolvedExerciseId in SPORTS_EXERCISE_MAP
        ? resolvedExerciseId
        : stCfg.activeExercise && stCfg.activeExercise !== 'auto' && stCfg.activeExercise !== 'rest'
          ? stCfg.activeExercise
          : 'jumping-jacks',
    hairDynDeg: 0,
  });

  const phasePropRef = useRef<'awaiting-level' | 'prep' | 'active' | 'rest'>(sportsPhase);
  phasePropRef.current = sportsPhase;
  const syncStartPropRef = useRef<React.MutableRefObject<number> | undefined>(sportsSyncStartMsRef);
  syncStartPropRef.current = sportsSyncStartMsRef;

  useEffect(() => {
    let raf = 0;
    let lastEmit = 0;
    const isActiveExercise =
      stCfg.isSimulating !== false &&
      stCfg.activeExercise !== 'rest' &&
      sportsPhase === 'active';
    const key = `${stCfg.level}|${stCfg.goal}|${stCfg.activeExercise}|${resolvedExerciseId ?? ''}|${sportsPhase}`;
    if (lastKeyRef.current !== key) {
      lastKeyRef.current = key;
      const extEpoch = syncStartPropRef.current?.current;
      startedAtRef.current =
        sportsPhase === 'active' && extEpoch && extEpoch > 0 ? extEpoch : performance.now();
      autoIdxRef.current = 0;
      autoSwitchRef.current = performance.now();
    }

    const step = (now: number) => {
      if (now - lastEmit >= 14) {
        lastEmit = now;
        let resolved: SportsExerciseId = 'jumping-jacks';
        const propEx = resolvedPropRef.current;
        if (propEx && propEx in SPORTS_EXERCISE_MAP) {
          resolved = propEx;
        } else if (stCfg.activeExercise === 'auto') {
          const plan = buildWorkoutPlan(stCfg.level, stCfg.goal);
          if (plan.exercises.length > 0) {
            if (isActiveExercise && now - autoSwitchRef.current >= 8500) {
              autoIdxRef.current = (autoIdxRef.current + 1) % plan.exercises.length;
              autoSwitchRef.current = now;
            }
            resolved = plan.exercises[autoIdxRef.current % plan.exercises.length].exercise.id;
          }
        } else if (stCfg.activeExercise && stCfg.activeExercise in SPORTS_EXERCISE_MAP) {
          resolved = stCfg.activeExercise as SportsExerciseId;
        }
        const curPhase = phasePropRef.current;
        const extEpoch = syncStartPropRef.current?.current;
        const elapsed =
          curPhase === 'active' && extEpoch && extEpoch > 0
            ? Math.max(0, (now - extEpoch) / 1000)
            : Math.max(0, (now - startedAtRef.current) / 1000);
        const pNow =
          curPhase !== 'active' || stCfg.activeExercise === 'rest' || stCfg.isSimulating === false
            ? computeRestSidePose(elapsed, curPhase === 'prep' ? 'prep' : 'rest')
            : computeSidePose(resolved, elapsed, stCfg.tempoScale ?? 1.0);
        const hs = hairSpringRef.current;
        const dt = hs.lastNow > 0 ? clamp((now - hs.lastNow) / 1000, 0.004, 0.05) : 0.02;
        hs.lastNow = now;
        const avgHandY = (pNow.nearHand.y + pNow.farHand.y) * 0.5;
        const vHipY = (pNow.hip.y - hs.prevHipY) / dt;
        const vHipX = (pNow.hip.x - hs.prevHipX) / dt;
        const vHandY = (avgHandY - hs.prevHandY) / dt;
        const vTorso = (pNow.torsoAngleDeg - hs.prevTorsoDeg) / dt;
        const vTwist = ((pNow.torsoTwist ?? 0) - hs.prevTwist) / dt;
        hs.prevHipY = pNow.hip.y;
        hs.prevHipX = pNow.hip.x;
        hs.prevHandY = avgHandY;
        hs.prevTorsoDeg = pNow.torsoAngleDeg;
        hs.prevTwist = pNow.torsoTwist ?? 0;

        // Livelier spring driven by body bounce, arm recoil velocity (visible even on upright lifts!), torso & twist
        const targetAngle = clamp(
          vHipY * 0.088 -
            vHipX * 0.045 +
            vHandY * 0.022 +
            vTorso * 0.22 -
            vTwist * 8.4 +
            Math.sin(elapsed * 3.8) * (curPhase === 'active' ? 3.2 : 1.5),
          -32,
          36
        );
        const stiffness = 72;
        const damping = 5.6;
        const acc = stiffness * (targetAngle - hs.angle) - damping * hs.vel;
        hs.vel += acc * dt;
        hs.angle = clamp(hs.angle + hs.vel * dt, -34, 38);

        setTick({ elapsed, exId: resolved, hairDynDeg: hs.angle });
      }
      // Keep gentle living animation running even in prep/rest/pause (breathing & balance sway!)
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [resolvedExerciseId, sportsPhase, stCfg.activeExercise, stCfg.goal, stCfg.isSimulating, stCfg.level, stCfg.tempoScale]);

  const isMale = config.gender === 'male';
  const def = SPORTS_EXERCISE_MAP[tick.exId] ?? SPORTS_EXERCISE_MAP.squat;
  const isRestPose =
    sportsPhase !== 'active' ||
    stCfg.activeExercise === 'rest' ||
    stCfg.isSimulating === false;
  const effIntensity = clamp(intensity, 0.24, 1.0);
  const pose = isRestPose
    ? computeRestSidePose(
        tick.elapsed,
        sportsPhase === 'awaiting-level' ? 'awaiting-level' : sportsPhase === 'prep' ? 'prep' : 'rest',
        effIntensity
      )
    : computeSidePose(tick.exId, tick.elapsed, stCfg.tempoScale ?? 1.0, effIntensity);
  const breathScale = 1 + (pose.breath ?? 0) * (0.022 + effIntensity * 0.036);
  const mouthBreathOpen = clamp(((pose.breath ?? 0) + 0.18) * (effIntensity >= 0.42 ? (effIntensity - 0.30) * 1.45 : 0), 0, 1);
  const weightLabel = isRestPose ? null : getExerciseWeightLabel(tick.exId, stCfg.level as FitnessLevel);
  const dbScale = clamp(getExerciseDumbbellScale(tick.exId, stCfg.level as FitnessLevel) * 1.0, 0.94, 1.52);
  const usesDumbbells = !isRestPose && Boolean(def.usesDumbbells);

  const torsoRad = (pose.torsoAngleDeg * Math.PI) / 180;
  // Shoulder socket sits anatomically over upper ribcage matched to TORSO_L = 104
  const shoulderBase: Pt = {
    x: pose.hip.x + Math.sin(torsoRad) * (TORSO_L - 8),
    y: pose.hip.y - Math.cos(torsoRad) * (TORSO_L - 8),
  };
  const nearSh: Pt = {
    x: shoulderBase.x + pose.nearShoulderOffset.x - Math.cos(torsoRad) * 2,
    y: shoulderBase.y + pose.nearShoulderOffset.y - Math.sin(torsoRad) * 2,
  };
  const farSh: Pt = {
    x: shoulderBase.x + pose.farShoulderOffset.x + Math.cos(torsoRad) * 5,
    y: shoulderBase.y + pose.farShoulderOffset.y + Math.sin(torsoRad) * 2.5 - 1,
  };
  const neckBase: Pt = {
    x: pose.hip.x + Math.sin(torsoRad) * TORSO_L,
    y: pose.hip.y - Math.cos(torsoRad) * TORSO_L,
  };
  const headAngleDeg = pose.torsoAngleDeg * 0.68 + pose.headPitchDeg;
  const headRad = (headAngleDeg * Math.PI) / 180;
  const neckTop: Pt = {
    x: neckBase.x + Math.sin(torsoRad * 0.85) * 17,
    y: neckBase.y - Math.cos(torsoRad * 0.85) * 17,
  };
  const headCenter: Pt = {
    x: neckTop.x + Math.sin(headRad) * 17,
    y: neckTop.y - Math.cos(headRad) * 17,
  };

  // Leg 2-bone IK (knees always bend FORWARD = +1!)
  const nearLegIK = solve2BoneIK(pose.hip, pose.nearFoot, THIGH_L, SHIN_L, 1);
  const farLegIK = solve2BoneIK({ x: pose.hip.x - 5, y: pose.hip.y - 2 }, pose.farFoot, THIGH_L, SHIN_L, 1);

  // Arm 2-bone IK: allow continuous bendDir override (e.g. jumping-jacks & boxing-guard) to prevent mid-motion elbow flips
  const armLenScale = clamp(pose.armLengthScale ?? 1, 0.28, 1.0);
  const effUpperArmL = UPPER_ARM_L * armLenScale;
  const effForeArmL = FORE_ARM_L * armLenScale;
  const nearArmBend: 1 | -1 =
    pose.nearArmBendOverride ??
    (pose.nearHand.y < nearSh.y ? (pose.nearElbowFwd ? -1 : 1) : (pose.nearElbowFwd ? 1 : -1));
  const farArmBend: 1 | -1 =
    pose.farArmBendOverride ??
    (pose.farHand.y < farSh.y ? (pose.farElbowFwd ? -1 : 1) : (pose.farElbowFwd ? 1 : -1));
  const nearArmIK = solve2BoneIK(nearSh, pose.nearHand, effUpperArmL, effForeArmL, nearArmBend);
  const farArmIK = solve2BoneIK(farSh, pose.farHand, effUpperArmL, effForeArmL, farArmBend);

  // Rich color palette matched to avatar config
  const skin = config.skinColor || '#E8B89A';
  const skinLit = shadeHex(skin, 20);
  const skinMid = skin;
  const skinShade = shadeHex(skin, -28);
  const skinDeep = shadeHex(skin, -54);
  const skinOutline = mixHex(skin, '#3B1E14', 0.56);
  const blushColor = mixHex(skin, '#DC6B64', 0.34);

  const shirt = config.shirtColor || '#0D9488';
  const shirtLit = shadeHex(shirt, 28);
  const shirtShade = shadeHex(shirt, -26);
  const shirtDeep = shadeHex(shirt, -52);
  const shirtOutline = mixHex(shirt, '#020617', 0.62);

  const pants = config.pantsColor || '#0F172A';
  const pantsLit = shadeHex(pants, 44);
  const pantsShade = shadeHex(pants, -10);
  const pantsDeep = shadeHex(pants, -28);
  const pantsOutline = mixHex(pants, '#020617', 0.68);

  const hair = config.hairColor || '#2C1E1A';
  const hairLit = shadeHex(hair, 38);
  const hairDark = shadeHex(hair, -28);
  const eyeIris = config.irisColor || '#4B3621';
  const eyebrowColor = config.eyebrowColor || hairDark;
  const lipTone = config.lipColor || mixHex(skin, '#B85C54', 0.52);
  const lipLine = mixHex(lipTone, '#3D1A18', 0.55);

  const clothingStyle = config.clothingStyle || (isMale ? 'sport-tee' : 'sport-top');
  const isSportTop = !isMale && (clothingStyle === 'sport-top' || clothingStyle === 'sweetheart-top');
  const isSleeveless =
    isSportTop ||
    clothingStyle === 'tank-top' ||
    clothingStyle === 'off-shoulder';
  const isLongSleeve =
    clothingStyle === 'track-jacket' ||
    clothingStyle === 'hoodie' ||
    clothingStyle === 'jacket' ||
    clothingStyle === 'blazer' ||
    clothingStyle === 'suit-tie' ||
    clothingStyle === 'turtleneck' ||
    clothingStyle === 'dress-shirt' ||
    clothingStyle === 'cardigan';

  const hairStyleId = config.hairStyle || 'default';
  const isPonytail = !isMale && hairStyleId === 'ponytail';
  const isBun = !isMale && hairStyleId === 'bun';
  const isHalfUp = !isMale && hairStyleId === 'half-up';
  // Sofia's 'side-part' (and 'bob', 'layered-wisps', 'default') are sleek chin/nape-length short chanel cuts!
  const isBob =
    !isMale &&
    (hairStyleId === 'bob' ||
      hairStyleId === 'side-part' ||
      hairStyleId === 'layered-wisps' ||
      hairStyleId === 'default');
  const isCurly = hairStyleId === 'curly' || hairStyleId === 'curly-fade';
  const isBraids = !isMale && hairStyleId === 'braids';
  const isPixie = !isMale && hairStyleId === 'pixie';
  const isWavy = !isMale && (hairStyleId === 'wavy-loose' || hairStyleId === 'wavy-full');
  const hasBangs = !isMale && (hairStyleId === 'bangs' || hairStyleId === 'curtain-bangs');
  const isMaleBuzz = isMale && (hairStyleId === 'buzz-cut' || hairStyleId === 'military-cut');
  const isMaleSlick = isMale && (hairStyleId === 'slick-back-man' || hairStyleId === 'swept-back' || hairStyleId === 'pompadour');
  const isMaleSpiky = isMale && hairStyleId === 'spiky';
  const isLongFlowing =
    !isMale && !isPonytail && !isBun && !isHalfUp && !isBob && !isBraids && !isPixie && !isCurly;

  const hasBeard = isMale && config.facialHairStyle && config.facialHairStyle !== 'none';
  const beardColor = config.facialHairColor || hairDark;

  const activeAvatarHeight = clamp(config.avatarHeight ?? (isMale ? 1.05 : 0.95), 0.84, 1.15);
  // Exact 1:1 height alignment to Face.tsx (574/1114 viewport ratio at Sofia's default 0.95 height!)
  const sideScale = clamp(1.09 * (activeAvatarHeight / 0.95), 0.96, 1.32);
  // Balanced natural side head proportion (with sideScale = 1.09, ~1.16 Real / ~1.63 Toon)
  const sideHeadScale = clamp(headScaleToSideHeadScale(config.headScale), 0.96, 1.58);

  // Subtle natural bust response matching config.bustSize scaled identically to TORSO_L = 104 (smooth collarbone, no upper hump!)
  const bustExtra = !isMale ? clamp((config.bustSize ?? 0.35) - 0.35, -0.35, 0.55) * 6.0 : 0;
  const fBustPeakX = (18.6 + bustExtra).toFixed(1);
  const fBustTopX = (15.8 + bustExtra * 0.65).toFixed(1);
  const fBustLowX = (17.8 + bustExtra * 0.65).toFixed(1);
  const femaleTorsoPath = `M -14,-8 C -10,-28 -9,-48 -14,-70 C -16,-85 -11.5,-97 -4.6,-103.5 L 5.8,-103.5 C 8.4,-96.5 10.8,-86.5 12.5,-79 C ${fBustTopX},-74 ${fBustPeakX},-67 ${fBustLowX},-59 C 15.5,-52 12.5,-45 11.5,-35 C 10.5,-25 12.5,-16 14,-8 C 5,-4 -5,-4 -14,-8 Z`;
  const twistVal = clamp(pose.torsoTwist ?? 0, -1, 1);
  const twistShift = twistVal * 8.5;
  const twistWidthScale = 1 + Math.abs(twistVal) * 0.14;

  // True 1:1 athletic proportions matching frontal Face.tsx limbs
  const thighR0 = isMale ? 13.8 : 12.8;
  const thighR1 = isMale ? 8.8 : 7.8;
  const shinR0 = isMale ? 8.6 : 7.6;
  const shinR1 = isMale ? 5.2 : 4.5;
  const upperArmR0 = isMale ? 7.8 : 6.2;
  const upperArmR1 = isMale ? 5.8 : 4.6;
  const foreArmR0 = isMale ? 5.8 : 4.6;
  const foreArmR1 = isMale ? 4.2 : 3.4;

  const shadowScale = clamp(1 - pose.airGap * 0.008, 0.5, 1.0);
  // Livelier combined spring-damper physics + direct exercise impulse for expressive hair motion!
  const hairBounceDeg = clamp(tick.hairDynDeg + (pose.hairBounce ?? 0) * 0.55, -34, 38);

  const renderHand = (wrist: Pt, elbow: Pt, isFar: boolean, isFist: boolean) => {
    const angDeg = (Math.atan2(wrist.y - elbow.y, wrist.x - elbow.x) * 180) / Math.PI;
    const hScale = isMale ? 1.14 : 1.0;
    const fill = isFar ? `url(#${uid}-skinFarGrad)` : `url(#${uid}-skinGrad)`;
    const deepFill = isFar ? skinDeep : skinShade;
    const crease = isFar ? skinDeep : skinOutline;
    return (
      <g
        transform={`translate(${wrist.x.toFixed(1)} ${wrist.y.toFixed(1)}) rotate(${angDeg.toFixed(1)}) scale(${hScale.toFixed(2)})`}
      >
        {isFist ? (
          <>
            {/* Wrist bridge blending seamlessly from forearm cuff into athletic metacarpal back */}
            <path
              d="M -4.8,-3.5 C -1.8,-4.2 1.8,-5.8 6.8,-6.2 C 11.2,-6.6 15.2,-5.4 16.4,-3.2 C 17.6,-1.0 17.6,2.8 16.2,5.0 C 14.8,7.0 10.6,7.6 5.8,7.2 C 1.2,6.8 -2.0,5.2 -4.8,3.6 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.98"
              strokeLinejoin="round"
            />
            {/* Palmar hollow AO beneath curled phalanges */}
            <path
              d="M 5.2,-5.2 C 9.2,-5.8 13.8,-4.8 15.2,-2.2 C 15.8,0.4 15.4,3.4 14.2,5.2 C 11.8,6.6 7.8,6.6 5.0,5.6 Z"
              fill={skinDeep}
              opacity="0.22"
            />
            {/* 4 distinct stacked curled fingers (index top -> pinky bottom) with knuckle domes */}
            {[
              { y0: -5.6, y1: -2.2, xTip: 17.6, h: -4.0 },
              { y0: -2.5, y1: 1.0, xTip: 18.2, h: -0.8 },
              { y0: 0.8, y1: 4.1, xTip: 17.4, h: 2.4 },
              { y0: 3.8, y1: 6.7, xTip: 15.4, h: 5.2 },
            ].map((fg, i) => {
              const my = (fg.y0 + fg.y1) * 0.5;
              return (
                <g key={`fist-fg-${i}`}>
                  <path
                    d={`M 7.8,${fg.y0.toFixed(1)} C 12.6,${(fg.y0 - 0.5).toFixed(1)} ${fg.xTip.toFixed(1)},${(fg.y0 + 0.3).toFixed(1)} ${fg.xTip.toFixed(1)},${my.toFixed(1)} C ${fg.xTip.toFixed(1)},${(fg.y1 - 0.2).toFixed(1)} 12.6,${(fg.y1 + 0.5).toFixed(1)} 7.8,${fg.y1.toFixed(1)} C 6.6,${(my + 0.8).toFixed(1)} 6.6,${(my - 0.8).toFixed(1)} 7.8,${fg.y0.toFixed(1)} Z`}
                    fill={fill}
                    stroke={crease}
                    strokeWidth="0.72"
                    strokeLinejoin="round"
                  />
                  {/* Proximal/middle knuckle crease */}
                  <path
                    d={`M 12.4,${(fg.y0 + 0.6).toFixed(1)} Q 13.0,${my.toFixed(1)} 12.2,${(fg.y1 - 0.6).toFixed(1)}`}
                    fill="none"
                    stroke={crease}
                    strokeWidth="0.62"
                    opacity="0.52"
                    strokeLinecap="round"
                  />
                  {/* Subtle knuckle ridge highlight */}
                  <path
                    d={`M 9.0,${fg.h.toFixed(1)} L ${(fg.xTip - 2.6).toFixed(1)},${(fg.h + 0.1).toFixed(1)}`}
                    fill="none"
                    stroke="rgba(255,255,255,0.34)"
                    strokeWidth="0.92"
                    strokeLinecap="round"
                  />
                </g>
              );
            })}
            {/* Cast shadow beneath locking thumb onto curled index & middle fingers */}
            <path
              d="M -0.4,-2.8 C 2.4,-5.0 5.4,-5.2 7.8,-4.2 C 9.8,-3.3 11.6,-1.9 11.4,-0.2 C 11.1,1.3 8.8,1.8 6.4,0.8 C 4.2,-0.1 2.0,-0.8 0.2,-1.6 Z"
              fill={skinDeep}
              transform="translate(0.5 1.3)"
              opacity="0.32"
            />
            {/* Articulated 2-segment radial thumb tucked snugly across index/middle knuckles */}
            <path
              d="M -2.2,-2.6 C -0.4,-4.8 2.2,-5.8 4.4,-5.2 C 5.8,-4.8 6.8,-4.6 8.2,-4.0 C 10.2,-3.1 11.8,-1.8 11.4,-0.1 C 11.0,1.4 8.6,1.6 6.4,0.6 C 4.6,-0.2 3.2,-0.9 1.6,-1.4 C -0.2,-1.8 -1.8,-1.6 -2.2,-2.6 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.92"
              strokeLinejoin="round"
            />
            {/* Subtle thumb MCP bend + IP joint crease & warm dorsal highlight */}
            <path
              d="M 1.2,-4.4 Q 1.9,-2.9 1.2,-1.5 M 5.8,-4.5 Q 6.4,-2.2 5.4,-0.2"
              fill="none"
              stroke={crease}
              strokeWidth="0.60"
              opacity="0.50"
              strokeLinecap="round"
            />
            <path
              d="M 0.8,-3.8 Q 3.8,-4.7 6.2,-3.7 M 7.2,-3.3 Q 9.4,-2.4 10.4,-0.9"
              fill="none"
              stroke="rgba(255,255,255,0.36)"
              strokeWidth="0.95"
              strokeLinecap="round"
            />
            {/* Hypothenar heel crease */}
            <path
              d="M -2.2,2.4 Q 2.6,4.8 6.8,4.4"
              fill="none"
              stroke={skinDeep}
              strokeWidth="0.72"
              opacity="0.45"
              strokeLinecap="round"
            />
          </>
        ) : (
          <>
            {/* Back-layered pinky & ring fingers with relaxed gentle side-profile proportion */}
            <path
              d="M 9.6,1.8 C 13.0,2.2 16.2,2.8 18.6,3.8 C 19.9,4.3 20.0,5.5 18.9,6.0 C 17.7,6.5 15.0,5.8 12.2,5.4 L 9.0,5.0 Z"
              fill={deepFill}
              stroke={skinOutline}
              strokeWidth="0.78"
              strokeLinejoin="round"
              opacity="0.92"
            />
            <path
              d="M 10.4,0.4 C 14.2,0.6 18.0,1.0 21.0,2.0 C 22.4,2.4 22.5,3.8 21.3,4.4 C 19.8,4.9 16.4,4.1 13.0,3.7 L 9.8,3.3 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.82"
              strokeLinejoin="round"
            />
            {/* Longest middle finger slightly extending past index for true anatomical cascade */}
            <path
              d="M 10.6,-1.8 C 14.8,-1.9 19.0,-1.5 22.6,-0.3 C 24.0,0.1 24.1,1.6 22.7,2.2 C 21.1,2.7 17.0,2.1 13.0,1.8 L 9.8,1.5 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.84"
              strokeLinejoin="round"
            />
            {/* Seamless wrist -> metacarpal palm body with fleshy hypothenar heel & thenar contour */}
            <path
              d="M -4.8,-3.5 C -1.6,-4.4 2.8,-5.2 6.6,-4.8 C 9.4,-4.5 11.6,-4.0 12.8,-2.8 C 13.6,-1.6 13.6,2.2 12.2,4.4 C 10.4,6.4 6.2,6.6 2.0,5.8 C -1.2,5.2 -3.4,4.2 -4.8,3.4 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.95"
              strokeLinejoin="round"
            />
            {/* Foreground index finger with subtle joint taper, crease & nail edge */}
            <path
              d="M 10.0,-3.8 C 14.0,-4.1 18.0,-3.7 21.2,-2.6 C 22.6,-2.2 22.7,-0.6 21.3,0.0 C 19.6,0.6 15.8,0.0 12.0,-0.3 L 9.6,-0.6 Z"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.86"
              strokeLinejoin="round"
            />
            {/* Subtle inter-finger creases & PIP/DIP knuckle ticks */}
            <path
              d="M 14.2,-0.2 L 14.4,-3.3 M 18.0,0.0 L 18.2,-2.9 M 15.4,1.8 L 15.6,-1.3 M 19.2,1.9 L 19.4,-0.9 M 14.4,3.5 L 14.6,1.0"
              fill="none"
              stroke={crease}
              strokeWidth="0.54"
              opacity="0.44"
              strokeLinecap="round"
            />
            {/* Delicate dorsal fingernail cues peeking at tips of index & middle */}
            <path
              d="M 19.7,-2.5 C 21.0,-2.5 22.0,-1.9 21.8,-1.0 M 21.2,-0.3 C 22.5,-0.3 23.5,0.3 23.3,1.2"
              fill="none"
              stroke="rgba(255,245,240,0.70)"
              strokeWidth="0.90"
              strokeLinecap="round"
            />
            {/* Soft palmar hollow shade & curved life-line crease defining palm depth */}
            <path
              d="M 1.2,0.2 C 4.8,-0.6 8.2,0.6 9.8,3.2"
              fill="none"
              stroke={skinDeep}
              strokeWidth="0.82"
              opacity="0.42"
              strokeLinecap="round"
            />
            <ellipse
              cx="6.4"
              cy="2.2"
              rx="3.8"
              ry="2.0"
              fill={skinDeep}
              opacity="0.14"
            />
            {/* Relaxed anatomical thumb: low fleshy thenar mound + distinct MCP & IP joint articulation */}
            <path
              d="M -1.6,-3.0 C 0.2,-5.0 2.4,-6.8 4.4,-6.9 C 5.6,-6.9 6.6,-6.2 7.8,-6.0 C 9.6,-5.7 11.6,-5.4 12.6,-4.6 C 13.4,-3.9 13.0,-2.7 11.8,-2.5 C 10.2,-2.2 8.4,-2.8 6.8,-3.2 C 5.6,-3.4 4.8,-2.8 3.6,-1.8"
              fill={fill}
              stroke={skinOutline}
              strokeWidth="0.90"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            {/* Soft first web-space shadow separating tucked thumb base from index metacarpal */}
            <path
              d="M 5.6,-3.4 C 7.2,-3.6 8.8,-3.5 10.2,-2.9"
              fill="none"
              stroke={skinDeep}
              strokeWidth="0.80"
              opacity="0.44"
              strokeLinecap="round"
            />
            {/* Articulated MCP crease, IP joint tick, soft distal thumbnail & subtle rim highlight */}
            <path
              d="M 3.0,-5.4 Q 4.0,-4.0 3.6,-2.7 M 7.6,-5.8 Q 8.1,-4.4 7.4,-3.2"
              fill="none"
              stroke={crease}
              strokeWidth="0.56"
              opacity="0.48"
              strokeLinecap="round"
            />
            <path
              d="M 10.5,-5.0 C 11.8,-4.9 12.6,-4.4 12.5,-3.6"
              fill="none"
              stroke="rgba(255,245,240,0.72)"
              strokeWidth="0.88"
              strokeLinecap="round"
            />
            <path
              d="M 0.8,-4.2 Q 3.2,-6.0 5.6,-5.9 M 8.4,-5.3 Q 10.2,-5.0 11.4,-4.4 M 11.6,-2.4 Q 16.0,-2.7 19.6,-1.7 M 2.4,4.2 Q 6.4,5.4 10.2,4.4"
              fill="none"
              stroke="rgba(255,255,255,0.28)"
              strokeWidth="0.92"
              strokeLinecap="round"
            />
          </>
        )}
      </g>
    );
  };

  const renderShoe = (ankle: Pt, heelLift: number, isFar: boolean) => {
    const rot = heelLift * 36;
    const upperFill = isFar ? '#94A3B8' : `url(#${uid}-shoeUpperGrad)`;
    const soleFill = isFar ? '#1E293B' : '#0F172A';
    const accent = isFar ? 'rgba(20,184,166,0.58)' : '#2DD4BF';
    return (
      <g transform={`translate(${ankle.x.toFixed(1)} ${ankle.y.toFixed(1)}) rotate(${rot.toFixed(1)})`}>
        {/* Ankle sock collar */}
        <path
          d="M -7,-4 L 6,-4 L 7,1 L -8,1 Z"
          fill={isFar ? '#475569' : '#CBD5E1'}
          stroke="#0F172A"
          strokeWidth="0.9"
        />
        {/* Sculpted athletic upper */}
        <path
          d="M -11,-1.5 C -12,-1.5 -13,4.5 -12.5,8.5 L 30,8.8 C 31.2,4.5 27.6,1.2 21.5,0.4 C 15.2,-0.5 10.6,-2.2 6.8,-3.5 C 4.2,-2.2 -1.5,-1.2 -11,-1.5 Z"
          fill={upperFill}
          stroke="#0F172A"
          strokeWidth="1.25"
          strokeLinejoin="round"
        />
        {/* Heel stabilizer cup */}
        <path
          d="M -12,1.5 Q -6,2.2 -4,8.6 L -12.4,8.5 Z"
          fill={isFar ? '#334155' : '#1E293B'}
          opacity="0.88"
        />
        {/* Toe box breathable mesh highlight */}
        <path
          d="M 16,1.0 Q 25,2.0 28.5,6.2"
          fill="none"
          stroke="rgba(255,255,255,0.45)"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
        {/* Sculpted cushioning midsole + rubber outsole */}
        <path
          d="M -13.2,8.2 L 30.8,8.5 C 32.0,9.5 31.8,11.6 30.2,12.2 L -12.6,12.2 C -14.0,11.6 -14.2,9.2 -13.2,8.2 Z"
          fill={isFar ? '#CBD5E1' : '#F8FAFC'}
          stroke="#0F172A"
          strokeWidth="1.1"
        />
        <path
          d="M -12.4,10.6 L 30.4,10.8 C 30.8,11.8 30.0,12.6 29.0,12.6 L -11.8,12.6 C -13.0,12.4 -13.0,11.3 -12.4,10.6 Z"
          fill={soleFill}
        />
        {/* Laces & teal speed stripe */}
        <path d="M 8.2,-1.8 L 11.4,0.8 M 11.8,-0.8 L 14.8,1.5 M 15.0,0.2 L 17.6,2.2" stroke="#334155" strokeWidth="1.15" strokeLinecap="round" />
        <path d="M -3,4.2 Q 8,2.2 19,5.4" fill="none" stroke={accent} strokeWidth="2.3" strokeLinecap="round" />
      </g>
    );
  };

  const renderDumbbell = (hand: Pt, elbow: Pt, isFar: boolean) => {
    const angDeg = (Math.atan2(hand.y - elbow.y, hand.x - elbow.x) * 180) / Math.PI;
    const hScale = isMale ? 1.14 : 1.0;
    const skinFill = isFar ? `url(#${uid}-skinFarGrad)` : `url(#${uid}-skinGrad)`;
    const crease = isFar ? skinDeep : skinOutline;
    const plateStroke = isFar ? 'rgba(20,184,166,0.68)' : '#2DD4BF';
    const plateFill = isFar ? '#0F172A' : `url(#${uid}-dbGrad)`;
    const s = dbScale;
    const shaftHalf = 14.5 + clamp((s - 1) * 3.5, 0, 2.5);
    const hexPts = '-9.8,-5.7 -5.7,-9.8 5.7,-9.8 9.8,-5.7 9.8,5.7 5.7,9.8 -5.7,9.8 -9.8,5.7';
    const hexInPts = '-6.9,-4.0 -4.0,-6.9 4.0,-6.9 6.9,-4.0 6.9,4.0 4.0,6.9 -4.0,6.9 -6.9,4.0';
    return (
      <g
        transform={`translate(${hand.x.toFixed(1)} ${hand.y.toFixed(1)}) rotate(${angDeg.toFixed(1)})`}
      >
        {/* LAYER 1 (BEHIND HAND): Rear rubber hex plate + steel grip shaft in clear 3D perspective */}
        <g transform={`translate(7.5 0) rotate(-14) scale(${s.toFixed(2)})`}>
          {/* Far/upper rubber hex plate clearly peeking above the index edge of the fist */}
          <g transform={`translate(-1.8 ${(-shaftHalf).toFixed(1)}) scale(0.92)`}>
            <polygon points={hexPts} fill="#020617" transform="translate(-0.8 1.0)" opacity="0.65" />
            <polygon points={hexPts} fill={plateFill} stroke="#020617" strokeWidth="1.35" />
            <polygon points={hexInPts} fill="none" stroke={plateStroke} strokeWidth="1.4" opacity="0.88" />
            <circle cx="0" cy="0" r="2.8" fill={isFar ? '#64748B' : '#CBD5E1'} stroke="#0F172A" strokeWidth="0.8" />
          </g>
          {/* Knurled chrome handle shaft running cleanly through the gripping hand */}
          <rect
            x="-3.6"
            y={(-shaftHalf).toFixed(1)}
            width="7.2"
            height={(shaftHalf * 2).toFixed(1)}
            rx="2.6"
            fill={isFar ? '#64748B' : '#CBD5E1'}
            stroke="#0F172A"
            strokeWidth="0.95"
          />
          <line x1="-1.3" y1={(-shaftHalf + 2).toFixed(1)} x2="-1.3" y2={(shaftHalf - 2).toFixed(1)} stroke="rgba(255,255,255,0.58)" strokeWidth="0.95" />
          <line x1="1.6" y1={(-shaftHalf + 2).toFixed(1)} x2="1.6" y2={(shaftHalf - 2).toFixed(1)} stroke="rgba(15,23,42,0.40)" strokeWidth="0.9" />
          {/* Anodized teal locking collars framing both sides of the palm */}
          <rect x="-5.4" y={(-shaftHalf + 4.4).toFixed(1)} width="10.8" height="2.6" rx="0.9" fill="#14B8A6" stroke="#0F766E" strokeWidth="0.55" />
          <rect x="-5.4" y={(shaftHalf - 7.0).toFixed(1)} width="10.8" height="2.6" rx="0.9" fill="#14B8A6" stroke="#0F766E" strokeWidth="0.55" />
        </g>

        {/* LAYER 2 (MIDDLE): Seamless anatomical hand tightly wrapped around the dumbbell handle */}
        <g transform={`scale(${hScale.toFixed(2)})`}>
          {/* Wrist & rounded metacarpal palm silhouette */}
          <path
            d="M -5.4,-3.6 C -2.2,-5.0 3.0,-6.8 8.8,-6.6 C 13.4,-6.4 16.0,-4.0 16.0,0.0 C 16.0,4.2 13.4,7.0 8.6,7.4 C 3.2,7.8 -1.8,5.6 -5.2,3.6 Z"
            fill={skinFill}
            stroke={skinOutline}
            strokeWidth="0.98"
            strokeLinejoin="round"
          />
          {/* Contact occlusion shadow tucked beneath finger wrap */}
          <path
            d="M 4.4,-5.4 C 7.8,-6.0 12.6,-5.2 14.0,-3.0 L 13.8,4.4 C 12.0,6.4 7.0,6.6 4.2,5.6 Z"
            fill={skinDeep}
            opacity="0.24"
          />
          {/* 4 sculpted organic tapered fingers curving cleanly over the shaft */}
          {[
            { y0: -6.0, y1: -2.4, xTip: 13.6, h: -4.2 },
            { y0: -2.6, y1: 1.0, xTip: 14.6, h: -0.8 },
            { y0: 0.8, y1: 4.3, xTip: 13.6, h: 2.5 },
            { y0: 4.0, y1: 7.0, xTip: 11.4, h: 5.5 },
          ].map((fg, i) => {
            const my = (fg.y0 + fg.y1) * 0.5;
            return (
              <g key={`db-fg-${i}`}>
                <path
                  d={`M 4.2,${fg.y0.toFixed(1)} C 9.4,${(fg.y0 - 0.5).toFixed(1)} ${fg.xTip.toFixed(1)},${(fg.y0 + 0.3).toFixed(1)} ${fg.xTip.toFixed(1)},${my.toFixed(1)} C ${fg.xTip.toFixed(1)},${(fg.y1 - 0.2).toFixed(1)} 9.4,${(fg.y1 + 0.5).toFixed(1)} 4.2,${fg.y1.toFixed(1)} C 3.2,${(my + 0.8).toFixed(1)} 3.2,${(my - 0.8).toFixed(1)} 4.2,${fg.y0.toFixed(1)} Z`}
                  fill={skinFill}
                  stroke={crease}
                  strokeWidth="0.72"
                  strokeLinejoin="round"
                />
                <path
                  d={`M 6.8,${fg.h.toFixed(1)} L ${(fg.xTip - 2.2).toFixed(1)},${(fg.h + 0.1).toFixed(1)}`}
                  fill="none"
                  stroke="rgba(255,255,255,0.38)"
                  strokeWidth="0.92"
                  strokeLinecap="round"
                />
                <path
                  d={`M 9.6,${(fg.y0 + 0.6).toFixed(1)} Q 10.2,${my.toFixed(1)} 9.4,${(fg.y1 - 0.6).toFixed(1)}`}
                  fill="none"
                  stroke={crease}
                  strokeWidth="0.58"
                  opacity="0.50"
                  strokeLinecap="round"
                />
              </g>
            );
          })}
          {/* Shadow cast under locking radial thumb onto knuckles */}
          <path
            d="M -1.0,-2.8 C 2.0,-5.0 5.0,-5.2 7.4,-4.2 C 9.4,-3.4 11.0,-2.1 10.8,-0.5 C 10.5,1.0 8.2,1.5 6.0,0.5 C 3.8,-0.3 1.6,-1.0 0.0,-1.6 Z"
            fill={skinDeep}
            transform="translate(0.5 1.3)"
            opacity="0.30"
          />
          {/* Articulated 2-segment thenar pad & locking thumb wrapping snugly across bar */}
          <path
            d="M -2.2,-2.6 C -0.4,-4.8 2.2,-5.8 4.4,-5.2 C 5.8,-4.8 6.8,-4.6 8.2,-4.0 C 10.2,-3.1 11.4,-1.8 11.0,-0.2 C 10.6,1.2 8.2,1.4 6.0,0.5 C 4.2,-0.3 2.8,-0.9 1.2,-1.4 C -0.4,-1.8 -1.8,-1.6 -2.2,-2.6 Z"
            fill={skinFill}
            stroke={skinOutline}
            strokeWidth="0.92"
            strokeLinejoin="round"
          />
          <path
            d="M 0.8,-3.8 Q 3.8,-4.7 6.0,-3.7 M 7.0,-3.3 Q 9.0,-2.5 10.0,-1.0"
            fill="none"
            stroke="rgba(255,255,255,0.38)"
            strokeWidth="0.95"
            strokeLinecap="round"
          />
          <path
            d="M 1.4,-4.3 Q 2.0,-2.9 1.3,-1.5 M 5.6,-4.5 Q 6.2,-2.2 5.2,-0.2 M -2.8,-1.8 Q -1.6,0.6 -2.6,3.2"
            fill="none"
            stroke={skinDeep}
            strokeWidth="0.66"
            opacity="0.46"
            strokeLinecap="round"
          />
        </g>

        {/* LAYER 3 (IN FRONT OF HAND): Near rubber hex plate clearly visible below the pinky edge — never swallowed by the hand! */}
        <g transform={`translate(7.5 0) rotate(-14) scale(${s.toFixed(2)})`}>
          <g transform={`translate(1.8 ${shaftHalf.toFixed(1)}) scale(1.0)`}>
            <polygon points={hexPts} fill="#020617" transform="translate(1.1 1.2)" opacity="0.58" />
            <polygon points={hexPts} fill={plateFill} stroke="#020617" strokeWidth="1.35" />
            <polygon points={hexInPts} fill="none" stroke={plateStroke} strokeWidth="1.5" />
            <circle cx="0" cy="0" r="3.0" fill={isFar ? '#64748B' : '#E2E8F0'} stroke="#0F172A" strokeWidth="0.85" />
            <circle cx="-0.9" cy="-0.9" r="1.05" fill="rgba(255,255,255,0.82)" />
          </g>
        </g>
      </g>
    );
  };

  // Precompute sculpted limb geometries
  const farThigh = buildLimbGeometry({ x: pose.hip.x - 5, y: pose.hip.y - 2 }, farLegIK.joint, thighR0, thighR1, 4.2, 4.0, 0.36);
  const farShin = buildLimbGeometry(farLegIK.joint, farLegIK.end, shinR0, shinR1, 0.8, 5.2, 0.34);
  const nearThigh = buildLimbGeometry(pose.hip, nearLegIK.joint, thighR0 + 0.6, thighR1 + 0.4, 5.4, 4.6, 0.36);
  const nearShin = buildLimbGeometry(nearLegIK.joint, nearLegIK.end, shinR0 + 0.4, shinR1 + 0.2, 1.0, 6.2, 0.33);

  const farUpperArm = buildLimbGeometry(farSh, farArmIK.joint, upperArmR0, upperArmR1, 2.0, 2.2, 0.42);
  const farForeArm = buildLimbGeometry(farArmIK.joint, farArmIK.end, foreArmR0, foreArmR1, 1.8, 1.2, 0.32);
  const nearUpperArm = buildLimbGeometry(nearSh, nearArmIK.joint, upperArmR0 + 0.5, upperArmR1 + 0.3, 2.6, 2.8, 0.42);
  const nearForeArm = buildLimbGeometry(nearArmIK.joint, nearArmIK.end, foreArmR0 + 0.2, foreArmR1, 2.2, 1.5, 0.30);

  // Short/long sleeve cuff aligned along the upper arm vector (omitted for sport-top / tank-top sleeveless cuts!)
  const renderSleeveCap = (sh: Pt, el: Pt, isFar: boolean) => {
    if (isSleeveless) return null;
    const ux = el.x - sh.x;
    const uy = el.y - sh.y;
    const len = Math.max(1, Math.hypot(ux, uy));
    const sleeveLen = isLongSleeve ? Math.min(len, 50) : 22;
    const endPt: Pt = { x: sh.x + (ux / len) * sleeveLen, y: sh.y + (uy / len) * sleeveLen };
    const nx = uy / len;
    const ny = -ux / len;
    const rTop = upperArmR0 + (isMale ? 2.0 : 1.5);
    const rCuff = (isLongSleeve ? upperArmR1 : upperArmR0) + (isMale ? 1.1 : 0.7);
    const cap = buildLimbGeometry(sh, endPt, rTop, rCuff, 1.2, 1.2, 0.45);
    return (
      <g>
        <path
          d={cap.path}
          fill={isFar ? `url(#${uid}-shirtFarGrad)` : `url(#${uid}-shirtGrad)`}
          stroke={shirtOutline}
          strokeWidth="1.2"
        />
        {/* Sleeve hem seam + cast drop shadow onto skin below */}
        <line
          x1={(endPt.x - nx * rCuff).toFixed(1)}
          y1={(endPt.y - ny * rCuff).toFixed(1)}
          x2={(endPt.x + nx * rCuff).toFixed(1)}
          y2={(endPt.y + ny * rCuff).toFixed(1)}
          stroke={shirtDeep}
          strokeWidth="2.4"
          strokeLinecap="round"
        />
        <line
          x1={(endPt.x - nx * (rCuff - 0.6) + (ux / len) * 2.2).toFixed(1)}
          y1={(endPt.y - ny * (rCuff - 0.6) + (uy / len) * 2.2).toFixed(1)}
          x2={(endPt.x + nx * (rCuff - 0.6) + (ux / len) * 2.2).toFixed(1)}
          y2={(endPt.y + ny * (rCuff - 0.6) + (uy / len) * 2.2).toFixed(1)}
          stroke={skinDeep}
          strokeWidth="2.2"
          opacity="0.34"
          strokeLinecap="round"
        />
        {!isFar && (
          <path
            d={cap.highlightPath}
            fill="none"
            stroke="rgba(255,255,255,0.28)"
            strokeWidth="2.1"
            strokeLinecap="round"
          />
        )}
      </g>
    );
  };

  return (
    <div className={`relative flex flex-col items-center justify-end select-none ${className}`}>
      <svg
        viewBox="30 -51 312 547"
        className="h-full max-h-full w-auto"
        role="img"
        aria-label={`Vista lateral: ${def.name}`}
      >
        <defs>
          {/* Key light from upper-front-right (+X, -Y) giving rich 3D volume */}
          <linearGradient id={`${uid}-skinGrad`} x1="1" y1="0" x2="0" y2="0.6">
            <stop offset="0%" stopColor={skinLit} />
            <stop offset="48%" stopColor={skinMid} />
            <stop offset="100%" stopColor={skinShade} />
          </linearGradient>
          <linearGradient id={`${uid}-skinFarGrad`} x1="1" y1="0" x2="0" y2="0.8">
            <stop offset="0%" stopColor={skinShade} />
            <stop offset="100%" stopColor={skinDeep} />
          </linearGradient>
          <radialGradient id={`${uid}-headSkinGrad`} cx="68%" cy="38%" r="64%">
            <stop offset="0%" stopColor={skinLit} />
            <stop offset="56%" stopColor={skinMid} />
            <stop offset="100%" stopColor={skinShade} />
          </radialGradient>
          <radialGradient id={`${uid}-cheekBlush`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={rgbaHex(blushColor, 0.42)} />
            <stop offset="100%" stopColor={rgbaHex(blushColor, 0)} />
          </radialGradient>

          <linearGradient id={`${uid}-shirtGrad`} x1="1" y1="0.1" x2="0" y2="0.9">
            <stop offset="0%" stopColor={shirtLit} />
            <stop offset="50%" stopColor={shirt} />
            <stop offset="100%" stopColor={shirtShade} />
          </linearGradient>
          <linearGradient id={`${uid}-shirtFarGrad`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor={shirtShade} />
            <stop offset="100%" stopColor={shirtDeep} />
          </linearGradient>

          <linearGradient id={`${uid}-pantsGrad`} x1="1" y1="0" x2="0" y2="0.8">
            <stop offset="0%" stopColor={pantsLit} />
            <stop offset="52%" stopColor={pants} />
            <stop offset="100%" stopColor={pantsShade} />
          </linearGradient>
          <linearGradient id={`${uid}-pantsFarGrad`} x1="1" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={pantsShade} />
            <stop offset="100%" stopColor={pantsDeep} />
          </linearGradient>

          <linearGradient id={`${uid}-hairGrad`} x1="0.7" y1="0" x2="0.1" y2="1">
            <stop offset="0%" stopColor={hairLit} />
            <stop offset="46%" stopColor={hair} />
            <stop offset="100%" stopColor={hairDark} />
          </linearGradient>

          <linearGradient id={`${uid}-shoeUpperGrad`} x1="0.8" y1="0" x2="0.2" y2="1">
            <stop offset="0%" stopColor="#FFFFFF" />
            <stop offset="58%" stopColor="#E2E8F0" />
            <stop offset="100%" stopColor="#94A3B8" />
          </linearGradient>

          <linearGradient id={`${uid}-dbGrad`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#334155" />
            <stop offset="50%" stopColor="#1E293B" />
            <stop offset="100%" stopColor="#020617" />
          </linearGradient>

          <linearGradient id={`${uid}-bgMat`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="rgba(15,23,42,0)" />
            <stop offset="100%" stopColor="rgba(20,184,166,0.16)" />
          </linearGradient>

          {/* Continuous smoothed female torso clipPath so cropped sport-top sits 100% flush with natural collarbone slope */}
          <clipPath id={`${uid}-femaleTorsoClip`}>
            <path d={femaleTorsoPath} />
          </clipPath>
        </defs>

        {/* Subtle biomechanical vertical plumb line */}
        <line
          x1="172"
          y1="26"
          x2="172"
          y2={FLOOR_Y}
          stroke="rgba(45,212,191,0.20)"
          strokeWidth="1.3"
          strokeDasharray="5 6"
        />

        {/* Grounded gym floor mat + layered air-gap contact shadow (exact floor alignment with Face.tsx) */}
        <rect x="28" y={FLOOR_Y - 1} width="284" height="10" rx="5" fill="#0F172A" stroke="#14B8A6" strokeWidth="1.1" opacity="0.72" />
        <line x1="34" y1={FLOOR_Y + 0.5} x2="306" y2={FLOOR_Y + 0.5} stroke="rgba(45,212,191,0.58)" strokeWidth="1.5" strokeLinecap="round" />
        <rect x="28" y={FLOOR_Y} width="284" height="12" rx="4" fill={`url(#${uid}-bgMat)`} opacity="0.65" />
        <ellipse
          cx={pose.hip.x + 2}
          cy={FLOOR_Y + 3}
          rx={68 * shadowScale}
          ry={8.6 * shadowScale}
          fill="rgba(0,0,0,0.62)"
        />
        <ellipse
          cx={pose.hip.x + 2}
          cy={FLOOR_Y + 2}
          rx={44 * shadowScale}
          ry={4.8 * shadowScale}
          fill="rgba(2,6,23,0.72)"
        />

        {/* Scale athlete cleanly from grounded floor line so head-to-foot matches Face.tsx */}
        <g transform={`translate(170 ${FLOOR_Y}) scale(${sideScale.toFixed(4)}) translate(-170 ${-FLOOR_Y})`}>

        {/* FAR ARM (sculpted, slightly dimmed behind torso/head for crisp depth separation) */}
        <g opacity="0.86">
          <path d={farUpperArm.path} fill={`url(#${uid}-skinFarGrad)`} stroke={skinOutline} strokeWidth="1.0" />
          {renderSleeveCap(farSh, farArmIK.joint, true)}
          <path d={farForeArm.path} fill={`url(#${uid}-skinFarGrad)`} stroke={skinOutline} strokeWidth="1.0" />
          {usesDumbbells
            ? renderDumbbell(farArmIK.end, farArmIK.joint, true)
            : renderHand(farArmIK.end, farArmIK.joint, true, Boolean(pose.fistMode))}
        </g>

        {/* FAR LEG (sculpted thigh & calf behind + crisp studio rim contour) */}
        <g>
          <path
            d={farThigh.path}
            fill={`url(#${uid}-pantsFarGrad)`}
            stroke={pantsOutline}
            strokeWidth="1.1"
          />
          <path
            d={farThigh.highlightPath}
            fill="none"
            stroke="rgba(186,230,253,0.22)"
            strokeWidth="1.4"
            strokeLinecap="round"
          />
          <path
            d={farShin.path}
            fill={isMale ? `url(#${uid}-skinFarGrad)` : `url(#${uid}-pantsFarGrad)`}
            stroke={isMale ? skinOutline : pantsOutline}
            strokeWidth="1.1"
          />
          {!isMale && (
            <path
              d={farShin.highlightPath}
              fill="none"
              stroke="rgba(153,246,228,0.22)"
              strokeWidth="1.2"
              strokeLinecap="round"
            />
          )}
          {renderShoe(farLegIK.end, pose.farHeelLift, true)}
        </g>

        {/* SCULPTED ANATOMICAL TORSO (1:1 TORSO_L = 104 matched to Face.tsx, crisp hip/glute rim light!) */}
        <g transform={`translate(${pose.hip.x.toFixed(1)} ${pose.hip.y.toFixed(1)}) rotate(${pose.torsoAngleDeg.toFixed(1)})`}>
          {/* Sculpted pelvis / athletic leggings / shorts seat with glute contour + rim light */}
          <path
            d={
              isMale
                ? 'M -20,-2 C -22,-15 -12,-23 0,-21 C 12,-21 20,-15 18,0 C 16,13 8,20 -3,20 C -15,20 -19,11 -20,-2 Z'
                : 'M -22,-2 C -24,-13 -13,-22 0,-20 C 12,-20 19,-14 17,0 C 15,13 7,20 -5,21 C -17,21 -21,11 -22,-2 Z'
            }
            fill={`url(#${uid}-pantsGrad)`}
            stroke={pantsOutline}
            strokeWidth="1.2"
          />
          {/* Deep posterior glute & lumbar cast shadow */}
          <path
            d="M -19,-2 C -19,10 -12,18 -3,18 C -10,13 -13,5 -13,-5 C -13,-12 -9,-18 -3,-20 C -13,-19 -20,-12 -19,-2 Z"
            fill={pantsDeep}
            opacity="0.45"
          />
          {/* Crisp studio rim highlight separating hip & glutes from dark gym background */}
          <path
            d={
              isMale
                ? 'M -20,-2 C -22,-14 -12,-22 0,-21 M -19,2 C -18,12 -12,18 -4,19'
                : 'M -22,-2 C -24,-13 -13,-21 0,-20 M -21,2 C -20,12 -14,19 -5,20'
            }
            fill="none"
            stroke="rgba(186,230,253,0.42)"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
          <path
            d="M 13,-14 C 17,-8 17,2 14,10"
            fill="none"
            stroke="rgba(153,246,228,0.34)"
            strokeWidth="1.3"
            strokeLinecap="round"
          />

          {isSportTop ? (
            <g transform={`scale(${(twistWidthScale * breathScale).toFixed(3)} 1)`}>
              {/* One seamless continuous female torso silhouette (TORSO_L = 104, smooth collarbone!) */}
              <path d={femaleTorsoPath} fill={`url(#${uid}-skinGrad)`} />
              {/* Tailored athletic cropped sport-top clipped strictly inside the continuous torso silhouette */}
              <g clipPath={`url(#${uid}-femaleTorsoClip)`}>
                {/* Subtle posterior shadow along bare lower back & midriff */}
                <path
                  d="M -11,-13 C -8,-29 -7,-44 -11,-59"
                  fill="none"
                  stroke={skinDeep}
                  strokeWidth="3.4"
                  opacity="0.34"
                  strokeLinecap="round"
                />
                {/* Soft waist/oblique muscle contour line */}
                <path
                  d={`M ${(5 + twistShift * 0.45).toFixed(1)},-46 C ${(7 + twistShift * 0.45).toFixed(1)},-34 ${(6 + twistShift * 0.45).toFixed(1)},-21 ${(5 + twistShift * 0.45).toFixed(1)},-11`}
                  fill="none"
                  stroke={skinShade}
                  strokeWidth="1.25"
                  opacity="0.44"
                  strokeLinecap="round"
                />
                {/* Soft drop shadow cast by top elastic band onto bare ribcage */}
                <path
                  d="M -18,-49 Q 3,-47 26,-50"
                  fill="none"
                  stroke={skinDeep}
                  strokeWidth="2.9"
                  opacity="0.34"
                  strokeLinecap="round"
                />
                {/* Sleek athletic sports bra cut: diagonal back armhole -> natural bust -> slim shoulder strap */}
                <path
                  d="M -23,-51 L -23,-70 C -15,-70 -8,-75 -6.5,-88 L -6.5,-108 L 4,-108 L 5,-89 C 8,-83 15,-80 26,-80 L 29,-51 Z"
                  fill={`url(#${uid}-shirtGrad)`}
                  stroke={shirtOutline}
                  strokeWidth="1.0"
                />
                {/* Wide fitted elastic underband */}
                <path d="M -21,-56 L 28,-56 L 28,-50 L -21,-50 Z" fill={shirtDeep} opacity="0.56" />
                <path
                  d="M -18,-53.5 Q 3,-52.5 24,-53.5"
                  fill="none"
                  stroke="rgba(255,255,255,0.24)"
                  strokeWidth="0.9"
                />
                {/* Neckline trim seam */}
                <path
                  d="M -18,-70 C -11,-70 -7,-75 -6.5,-88 L -6.5,-106"
                  fill="none"
                  stroke={shirtOutline}
                  strokeWidth="1.05"
                />
                <path
                  d="M 4,-106 L 5,-89 C 8,-83 15,-80 24,-80"
                  fill="none"
                  stroke={shirtOutline}
                  strokeWidth="1.05"
                />
                {/* Bust lit highlight + dynamic ribcage seam showing trunk twist! */}
                <path
                  d={`M ${(10 + twistShift * 0.45).toFixed(1)},-76 C ${(14 + twistShift * 0.45).toFixed(1)},-71 ${(16.5 + twistShift * 0.45).toFixed(1)},-65 ${(15 + twistShift * 0.45).toFixed(1)},-59`}
                  fill="none"
                  stroke="rgba(255,255,255,0.34)"
                  strokeWidth="2.0"
                  strokeLinecap="round"
                />
                {Math.abs(twistVal) > 0.12 && (
                  <path
                    d={`M ${(twistShift * 0.9).toFixed(1)},-101 C ${(twistShift * 1.1).toFixed(1)},-76 ${(twistShift * 0.6).toFixed(1)},-52 ${(twistShift * 0.15).toFixed(1)},-10`}
                    fill="none"
                    stroke="rgba(255,255,255,0.26)"
                    strokeWidth="1.2"
                    strokeDasharray="3 3"
                  />
                )}
                <path
                  d="M -11,-54 C -13,-60 -13,-65 -11,-69"
                  fill="none"
                  stroke={shirtDeep}
                  strokeWidth="2.5"
                  opacity="0.44"
                  strokeLinecap="round"
                />
              </g>
              {/* Single crisp outer torso silhouette contour over both skin and top */}
              <path
                d={femaleTorsoPath}
                fill="none"
                stroke={skinOutline}
                strokeWidth="1.15"
                strokeLinejoin="round"
              />
            </g>
          ) : (
            <g transform={`scale(${twistWidthScale.toFixed(3)} 1)`}>
              {/* Full Athletic Torso Tee / Tank / Jacket scaled to TORSO_L = 104 */}
              <path
                d={
                  isMale
                    ? 'M -16,-8 C -15,-29 -13,-49 -18,-72 C -20,-85 -15,-99 -5,-104 L 7,-104 C 11,-96 15,-86 16.5,-76 C 19.5,-68 20.5,-60 18,-49 C 15.5,-36 14,-23 15.5,-8 C 6.5,-4 -6.5,-4 -16,-8 Z'
                    : femaleTorsoPath
                }
                fill={`url(#${uid}-shirtGrad)`}
                stroke={shirtOutline}
                strokeWidth="1.2"
                strokeLinejoin="round"
              />
              {/* Deep posterior ribcage / lumbar shadow + crisp rim light */}
              <path
                d={
                  isMale
                    ? 'M -12,-15 C -10.5,-36 -10,-54 -14,-75 C -15.5,-86 -12,-96 -6.5,-101'
                    : 'M -11,-15 C -7.5,-34 -6.5,-52 -11,-72 C -12.5,-85 -10,-94 -5,-99'
                }
                fill="none"
                stroke={shirtDeep}
                strokeWidth="3.5"
                opacity="0.48"
                strokeLinecap="round"
              />
              <path
                d="M -14,-16 C -11.5,-39 -10.5,-57 -15.5,-78"
                fill="none"
                stroke="rgba(203,213,225,0.24)"
                strokeWidth="1.15"
                strokeLinecap="round"
              />
              {/* Anterior chest highlight (lit side) */}
              <path
                d={
                  isMale
                    ? `M ${(10 + twistShift * 0.4).toFixed(1)},-88 C ${(15.5 + twistShift * 0.4).toFixed(1)},-76 ${(17 + twistShift * 0.4).toFixed(1)},-65 ${(15 + twistShift * 0.4).toFixed(1)},-55`
                    : `M ${(10 + twistShift * 0.4).toFixed(1)},-80 C ${(15 + twistShift * 0.4).toFixed(1)},-72 ${(17 + twistShift * 0.4).toFixed(1)},-65 ${(14 + twistShift * 0.4).toFixed(1)},-57`
                }
                fill="none"
                stroke="rgba(255,255,255,0.32)"
                strokeWidth="2.1"
                strokeLinecap="round"
              />
              {/* Dynamic athletic side seam showing real thoracic twist */}
              <path
                d={`M ${(1.5 + twistShift * 0.9).toFixed(1)},-98 C ${(2.5 + twistShift * 1.1).toFixed(1)},-70 ${(1 + twistShift * 0.5).toFixed(1)},-39 ${(1.5 + twistShift * 0.1).toFixed(1)},-10`}
                fill="none"
                stroke={shirtOutline}
                strokeWidth="0.95"
                opacity={Math.abs(twistVal) > 0.12 ? '0.62' : '0.32'}
                strokeDasharray="3 3"
              />
              {/* Crew-neck collar opening (or wider scoop for tank-top) */}
              <path
                d={isSleeveless ? 'M -8,-102 Q 3,-91 13,-94' : 'M -8,-102 Q 3,-96 11,-100'}
                fill="none"
                stroke={shirtDeep}
                strokeWidth="2.1"
                strokeLinecap="round"
              />
              {/* Hem seam & drop shadow over waist */}
              <path
                d="M -14,-8 C -5,-4 6,-4 14,-8"
                fill="none"
                stroke={shirtDeep}
                strokeWidth="2.3"
                strokeLinecap="round"
              />
            </g>
          )}

          {/* Seamless sculpted high-waisted compression fitness legging waistband hugging lower torso ON TOP of skin edge */}
          <g>
            {/* Soft contact shadow cast onto bare lower midriff right above high-waisted top edge */}
            {isSportTop && (
              <path
                d="M -12.6,-21.4 C -4,-23.6 4.8,-23.4 11.4,-21.0"
                fill="none"
                stroke={skinDeep}
                strokeWidth="2.0"
                opacity="0.32"
                strokeLinecap="round"
              />
            )}
            {/* Contoured tapered high-waisted athletic compression band (no boxy edges!) */}
            <path
              d={
                isMale
                  ? 'M -16.8,-6.2 C -6,-10.0 6,-10.0 16.0,-6.4 L 15.2,-15.8 C 5.5,-19.0 -5.5,-19.0 -16.0,-15.8 Z'
                  : 'M -17.2,-5.8 C -6.5,-9.2 5.5,-9.2 14.8,-6.0 C 13.8,-11.5 12.8,-16.8 11.8,-21.2 C 4.2,-23.8 -4.8,-23.8 -12.8,-21.4 C -14.5,-16.5 -16.0,-11.0 -17.2,-5.8 Z'
              }
              fill={`url(#${uid}-pantsGrad)`}
              stroke={pantsOutline}
              strokeWidth="1.05"
              strokeLinejoin="round"
            />
            {/* Soft lumbar/posterior compression shading on back side of band */}
            <path
              d={
                isMale
                  ? 'M -15.6,-15.4 L -16.2,-6.8 C -11,-8.4 -6,-9.0 -2,-9.2 L -2,-18.0 C -7,-17.8 -12,-17.0 -15.6,-15.4 Z'
                  : 'M -12.4,-20.8 C -13.9,-16.4 -15.2,-11.2 -16.4,-6.5 C -11.4,-8.2 -6.8,-8.8 -3,-9.0 C -2.8,-13.6 -3.2,-18.4 -3.6,-22.5 C -6.8,-22.3 -9.8,-21.8 -12.4,-20.8 Z'
              }
              fill={pantsDeep}
              opacity="0.46"
            />
            {/* Subtle V-contour double coverstitch seams & sleek teal waist accent */}
            <path
              d={
                isMale
                  ? 'M -15.4,-15.0 C -5,-18.0 5,-18.0 14.6,-15.2'
                  : 'M -12.4,-20.5 C -4.2,-23.0 4.2,-23.0 11.4,-20.4'
              }
              fill="none"
              stroke="rgba(224,242,254,0.62)"
              strokeWidth="1.1"
              strokeLinecap="round"
            />
            <path
              d={
                isMale
                  ? 'M -15.8,-11.6 C -5.5,-14.6 5.5,-14.6 15.0,-11.8'
                  : 'M -14.2,-14.8 C -5.2,-16.8 4.8,-16.6 13.0,-14.4'
              }
              fill="none"
              stroke="rgba(45,212,191,0.58)"
              strokeWidth="0.9"
              strokeLinecap="round"
            />
            <path
              d={
                isMale
                  ? 'M -16.2,-7.6 C -5.8,-10.8 5.8,-10.8 15.4,-7.8'
                  : 'M -16.0,-7.4 C -5.8,-10.6 5.0,-10.5 14.0,-7.5'
              }
              fill="none"
              stroke={pantsDeep}
              strokeWidth="1.4"
              opacity="0.72"
              strokeLinecap="round"
            />
            {/* Clean front satin compression highlight separating hips from dark background */}
            <path
              d={
                isMale
                  ? 'M 10.2,-14.8 L 10.8,-8.0'
                  : 'M 8.6,-19.6 C 9.4,-15.5 10.2,-11.5 10.6,-7.8'
              }
              fill="none"
              stroke="rgba(224,242,254,0.38)"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
            {/* Crisp rear lumbar contour rim */}
            <path
              d={
                isMale
                  ? 'M -16.0,-15.6 L -16.8,-6.6'
                  : 'M -12.8,-21.2 C -14.4,-16.4 -15.8,-11.2 -17.0,-6.0'
              }
              fill="none"
              stroke="rgba(186,230,253,0.46)"
              strokeWidth="1.25"
              strokeLinecap="round"
            />
          </g>
        </g>

        {/* SCULPTED SLENDER NECK aligned seamlessly with torso tilt & thorax top (zero base beak!) */}
        <g transform={`translate(${neckBase.x.toFixed(1)} ${neckBase.y.toFixed(1)}) rotate(${pose.torsoAngleDeg.toFixed(1)})`}>
          {/* Seamless skin fill blends invisibly onto bare chest (sport top) or seats cleanly into shirt collar */}
          <path
            d={
              isMale
                ? 'M -6.8,1.2 C -6.0,-1.6 -5.8,-4.5 -5.8,-9.0 L -5.8,-24.0 L 5.6,-24.0 L 5.6,-9.0 C 5.8,-4.2 6.2,-1.4 7.0,1.2 C 2.8,2.4 -2.6,2.4 -6.8,1.2 Z'
                : isSportTop
                  ? 'M -7.4,3.8 C -5.8,1.0 -4.8,-3.0 -4.8,-9.2 L -4.8,-24.0 L 4.4,-24.0 L 4.4,-9.2 C 4.6,-2.6 5.8,1.0 7.4,3.6 C 2.6,4.6 -2.6,4.6 -7.4,3.8 Z'
                  : 'M -5.6,1.2 C -5.0,-1.4 -4.8,-4.6 -4.8,-9.2 L -4.8,-24.0 L 4.4,-24.0 L 4.4,-9.2 C 4.6,-4.4 5.0,-1.4 5.8,1.2 C 2.2,2.4 -2.2,2.4 -5.6,1.2 Z'
            }
            fill={`url(#${uid}-skinGrad)`}
          />
          {/* Open left (nape) & right (throat) contour strokes ONLY — NO hard stroke across chest/base! */}
          <path
            d={
              isMale
                ? 'M -6.8,1.6 C -5.9,-1.8 -5.8,-6.5 -5.8,-24.0 M 7.2,1.4 C 5.9,-1.8 5.6,-6.5 5.6,-24.0'
                : 'M -5.8,1.4 C -4.9,-2.0 -4.8,-6.5 -4.8,-24.0 M 6.2,1.2 C 4.7,-2.0 4.4,-6.5 4.4,-24.0'
            }
            fill="none"
            stroke={skinOutline}
            strokeWidth="1.0"
            strokeLinecap="round"
          />
          {/* Subtle submental shadow tucked cleanly beneath chin inside the slender neck */}
          <path
            d={
              isMale
                ? 'M -5.2,-23.0 C -1.8,-17.8 2.4,-15.6 5.2,-17.8 L 5.2,-23.5 Z'
                : 'M -4.2,-23.0 C -1.4,-18.2 1.8,-16.2 4.1,-18.2 L 4.1,-23.5 Z'
            }
            fill={skinDeep}
            opacity="0.30"
          />
          {/* Delicate sternocleidomastoid (SCM) diagonal contour running from behind ear to clavicle */}
          <path
            d={
              isMale
                ? 'M -3.2,-19.0 C -1.2,-12.5 1.0,-6.5 3.6,-1.0'
                : 'M -2.6,-19.0 C -1.0,-12.5 0.8,-6.8 3.0,-1.2'
            }
            fill="none"
            stroke={skinShade}
            strokeWidth="1.45"
            opacity="0.44"
            strokeLinecap="round"
          />
          {/* Soft anterior throat highlight */}
          <path
            d={
              isMale
                ? 'M 0.8,-15.5 Q 2.8,-8.8 4.2,-2.2'
                : 'M 0.6,-15.5 Q 2.2,-9.0 3.4,-2.4'
            }
            fill="none"
            stroke="rgba(255,255,255,0.24)"
            strokeWidth="1.0"
            strokeLinecap="round"
          />
        </g>

        {/* Detailed Side-Profile Head facing RIGHT (+X), synced exactly with Front real-vs-toon ratio */}
        <g transform={`translate(${headCenter.x.toFixed(1)} ${headCenter.y.toFixed(1)}) rotate(${headAngleDeg.toFixed(1)}) translate(0 18) scale(${sideHeadScale.toFixed(4)}) translate(0 -18)`}>
          {/* Back hair matched accurately to config.hairStyle with lively spring-damper swaying! */}
          {isPonytail && (
            <g transform={`rotate(${(hairBounceDeg * 1.38).toFixed(1)} -16 -6)`}>
              <ellipse cx="-21" cy="-6" rx="4.2" ry="6.2" fill="#14B8A6" stroke="#0F172A" strokeWidth="0.9" />
              <path
                d="M -22,-11 C -38,-14 -48,2 -45,26 C -43,36 -38,44 -32,48 C -30,36 -30,22 -26,12 C -23,4 -21,-1 -22,-11 Z"
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="1.05"
              />
              <path
                d="M -28,-6 C -39,-4 -43,14 -39,34"
                fill="none"
                stroke="rgba(255,255,255,0.22)"
                strokeWidth="2.0"
                strokeLinecap="round"
              />
            </g>
          )}
          {isBun && (
            <g transform={`rotate(${(hairBounceDeg * 0.56).toFixed(1)} -18 -14)`}>
              <ellipse cx="-21" cy="-16" rx="9.5" ry="9" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="1.05" />
              <path d="M -27,-21 Q -20,-24 -15,-18" fill="none" stroke="rgba(255,255,255,0.25)" strokeWidth="1.6" strokeLinecap="round" />
            </g>
          )}
          {isHalfUp && (
            <g transform={`rotate(${(hairBounceDeg * 1.15).toFixed(1)} -14 -8)`}>
              {/* Crown half-up clip/knot */}
              <ellipse cx="-20" cy="-11" rx="6.2" ry="5.4" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="1.0" />
              <ellipse cx="-16" cy="-10" rx="2.6" ry="4.0" fill={shirtLit} stroke={shirtOutline} strokeWidth="0.7" />
              {/* Lower flowing waves swaying freely */}
              <path
                d="M -20,-6 C -30,10 -32,34 -26,64 C -22,76 -16,80 -11,72 C -8,56 -10,32 -6,12 L -8,-6 Z"
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="1.05"
              />
              <path
                d="M -18,6 C -24,26 -23,46 -18,66"
                fill="none"
                stroke="rgba(255,255,255,0.22)"
                strokeWidth="1.9"
                strokeLinecap="round"
              />
            </g>
          )}
          {isBraids && (
            <g transform={`rotate(${(hairBounceDeg * 1.18).toFixed(1)} -14 0)`}>
              <path
                d="M -18,-2 C -28,12 -30,34 -24,62 C -20,76 -16,86 -14,90 C -11,80 -10,64 -14,44 C -16,28 -12,12 -10,2 Z"
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="1.05"
              />
              <path d="M -22,12 L -16,18 M -24,26 L -16,32 M -23,40 L -15,46 M -22,54 L -14,60" stroke={hairDark} strokeWidth="1.2" strokeLinecap="round" />
            </g>
          )}
          {isBob && (
            <g transform={`rotate(${(hairBounceDeg * 1.02).toFixed(1)} -12 -12)`}>
              {/* Sleek short chanel / French bob curving neatly around jaw & nape with lively swing */}
              <path
                d="M -20,-8 C -27,2 -28,17 -23,28 C -18,33 -10,32 -5,26 C -2,21 -2,11 -4,2 L -8,-10 Z"
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="1.1"
                strokeLinejoin="round"
              />
              <path
                d="M -20,2 C -23,12 -22,22 -17,27"
                fill="none"
                stroke={hairDark}
                strokeWidth="2.0"
                opacity="0.38"
                strokeLinecap="round"
              />
              <path
                d="M -15,0 C -17,10 -16,20 -12,25"
                fill="none"
                stroke="rgba(255,255,255,0.24)"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </g>
          )}
          {isLongFlowing && (
            <g transform={`rotate(${(hairBounceDeg * 1.28).toFixed(1)} -12 -8)`}>
              {/* Flowing shoulder-length / long waves (extra wave amplitude for wavy-loose / wavy-full) */}
              <path
                d={
                  isWavy
                    ? 'M -18,-10 C -30,2 -24,20 -33,38 C -27,54 -31,70 -20,86 C -11,84 -5,72 -8,56 C -4,40 -10,24 -6,10 L -8,-8 Z'
                    : 'M -18,-10 C -28,4 -32,26 -29,52 C -28,68 -24,80 -18,86 C -11,84 -7,74 -6,60 C -4,44 -8,28 -6,12 L -8,-8 Z'
                }
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="1.1"
              />
              <path
                d="M -20,2 C -26,20 -25,44 -20,70"
                fill="none"
                stroke={hairDark}
                strokeWidth="2.4"
                opacity="0.38"
                strokeLinecap="round"
              />
              <path
                d="M -16,0 C -21,18 -19,42 -15,66"
                fill="none"
                stroke="rgba(255,255,255,0.22)"
                strokeWidth="2.0"
                strokeLinecap="round"
              />
            </g>
          )}
          {isCurly && (
            <g transform={`rotate(${(hairBounceDeg * 0.95).toFixed(1)} -14 -8)`}>
              <circle cx="-21" cy="-6" r="10.5" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="0.9" />
              <circle cx="-23" cy="8" r="10" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="0.9" />
              <circle cx="-18" cy="22" r="9.5" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="0.9" />
              {!isMale && <circle cx="-16" cy="36" r="9" fill={`url(#${uid}-hairGrad)`} stroke={hairDark} strokeWidth="0.9" />}
            </g>
          )}

          {/* Harmonious continuous side-profile head/face silhouette with defined chin & sculpted gonial angle */}
          <path
            d={
              isMale
                ? 'M -20,-4 C -21,-22 -8,-30 6,-29 C 16,-28 21,-21 21,-13 C 21,-10 21,-7 22,-4 L 27.6,3.4 C 28.4,4.8 27.6,6.4 25.4,6.6 L 22.0,6.6 C 21.8,8.4 22.4,9.8 23.2,11.0 C 23.6,11.8 22.6,13.0 21.6,13.4 C 22.4,14.6 22.0,16.2 20.6,16.8 C 21.0,19.8 19.6,23.6 15.8,24.6 C 11.4,25.2 4.6,23.2 -3.4,19.2 C -6.8,17.5 -9.0,15.6 -11.4,13.4 C -15.8,9.4 -19.2,4.2 -20,-4 Z'
                : 'M -19,-4 C -20,-21 -7,-29 6,-28 C 15,-27 20,-20 20,-12 C 20,-9 20,-6.5 21,-3.8 L 26.2,3.2 C 27.0,4.6 26.2,6.0 24.0,6.2 L 21.0,6.2 C 20.8,8.0 21.6,9.4 22.4,10.6 C 22.8,11.4 21.8,12.5 20.8,13.0 C 21.5,14.2 21.0,15.8 19.6,16.4 C 19.8,19.4 18.2,22.8 14.4,23.8 C 10.2,24.4 3.6,22.2 -3.6,18.0 C -6.8,16.1 -8.8,14.2 -11.2,12.0 C -15.4,8.2 -18.3,3.8 -19,-4 Z'
            }
            fill={`url(#${uid}-headSkinGrad)`}
            stroke={skinOutline}
            strokeWidth="1.15"
            strokeLinejoin="round"
          />

          {/* Soft cheek blush warmth */}
          <ellipse cx="10.5" cy="7.5" rx="6.2" ry="4.4" fill={`url(#${uid}-cheekBlush)`} />

          {/* Nose bridge specular highlight + soft nostril wing shadow */}
          <path
            d="M 21.4,-3.2 L 25.8,2.8"
            fill="none"
            stroke="rgba(255,255,255,0.34)"
            strokeWidth="1.35"
            strokeLinecap="round"
          />
          <path
            d="M 20.8,5.8 Q 22.6,6.8 23.6,5.8"
            fill="none"
            stroke={skinDeep}
            strokeWidth="0.95"
            opacity="0.55"
            strokeLinecap="round"
          />

          {/* Crisp sculpted mandibular contour, gonial angle & rising ramus connecting cleanly to ear */}
          <path
            d={
              isMale
                ? 'M -6.4,8.2 C -6.0,12.2 -5.8,15.6 -3.8,17.8 C 1.8,21.0 9.6,23.0 15.8,22.4'
                : 'M -6.2,7.8 C -5.8,11.6 -5.4,14.6 -3.6,16.8 C 1.4,19.8 8.8,21.8 14.4,21.4'
            }
            fill="none"
            stroke={skinShade}
            strokeWidth="2.0"
            opacity="0.52"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d={
              isMale
                ? 'M -5.8,8.4 C -5.4,12.0 -5.2,15.0 -3.4,17.2 C 2.0,20.4 9.8,22.2 15.8,21.6'
                : 'M -5.6,8.0 C -5.2,11.4 -4.9,14.0 -3.2,16.2 C 1.6,19.2 8.8,21.0 14.4,20.6'
            }
            fill="none"
            stroke="rgba(255,255,255,0.28)"
            strokeWidth="0.95"
            strokeLinecap="round"
          />
          {/* Crisp fine jawline-to-ear anatomical ink edge separating cheek from neck */}
          <path
            d={
              isMale
                ? 'M -6.6,7.6 C -6.2,11.8 -6.0,15.4 -4.2,18.0 C 1.8,21.8 10.0,24.2 15.8,24.2'
                : 'M -6.4,7.2 C -6.0,11.2 -5.7,14.4 -4.0,17.0 C 1.4,20.6 9.0,22.8 14.6,23.2'
            }
            fill="none"
            stroke={skinOutline}
            strokeWidth="0.88"
            opacity="0.72"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Optional male facial hair stubble / short trimmed beard contour */}
          {hasBeard && (
            <path
              d="M -4,8 C 0,16 6,21.5 14.8,22.8 C 19.2,22.6 20.8,19.0 20.6,15.8 L 16.2,14.8 C 12.2,16.8 5.2,15.8 0.2,9.2 Z"
              fill={rgbaHex(beardColor, 0.55)}
            />
          )}

          {/* Sculpted Profile Eye (sclera, colored iris, pupil, lash line & catchlight) */}
          <g transform="translate(13.6 -4.4)">
            <path
              d="M -4.2,0.4 C -2.2,-1.8 2.4,-2.2 4.4,-0.2 C 2.4,1.6 -1.6,1.8 -4.2,0.4 Z"
              fill="#F8FAFC"
              stroke={skinDeep}
              strokeWidth="0.55"
            />
            <ellipse cx="1.8" cy="-0.1" rx="1.7" ry="1.95" fill={eyeIris} />
            <ellipse cx="2.2" cy="-0.1" rx="0.9" ry="1.05" fill="#0F172A" />
            <circle cx="2.6" cy="-0.8" r="0.55" fill="#FFFFFF" />
            {/* Crisp upper eyelid & lashes */}
            <path
              d={
                isMale
                  ? 'M -4.6,0.2 C -2.4,-2.1 2.2,-2.4 4.8,-0.2'
                  : 'M -5.0,0.2 C -2.5,-2.3 2.3,-2.6 5.2,-0.1'
              }
              fill="none"
              stroke="#1E1B18"
              strokeWidth={isMale ? 1.4 : 1.7}
              strokeLinecap="round"
            />
            {!isMale && (
              <path
                d="M 4.4,-0.6 L 6.4,-1.8 M 3.2,-1.6 L 4.8,-3.1"
                stroke="#1E1B18"
                strokeWidth="0.95"
                strokeLinecap="round"
              />
            )}
            {/* Subtle upper lid crease */}
            <path
              d="M -3.5,-2.2 Q 0.4,-3.6 3.8,-2.2"
              fill="none"
              stroke={skinDeep}
              strokeWidth="0.65"
              opacity="0.48"
              strokeLinecap="round"
            />
          </g>

          {/* Expressive sculpted eyebrow */}
          <path
            d={
              isMale
                ? 'M 8.2,-9.6 C 12.2,-11.4 16.8,-11.0 19.6,-9.4'
                : 'M 8.4,-10.2 C 12.2,-12.2 16.6,-11.6 19.6,-9.6'
            }
            fill="none"
            stroke={eyebrowColor}
            strokeWidth={isMale ? 2.2 : 1.6}
            strokeLinecap="round"
          />

          {/* Refined sculpted lips & subtle energetic smile */}
          <path
            d={`M 21.8,10.6 C 19.6,10.2 17.6,11.0 16.2,${(12.2 - mouthBreathOpen * 0.35).toFixed(2)} C 17.8,${(12.8 - mouthBreathOpen * 0.25).toFixed(2)} 19.8,${(12.8 - mouthBreathOpen * 0.25).toFixed(2)} 21.4,${(12.4 - mouthBreathOpen * 0.3).toFixed(2)} Z`}
            fill={lipTone}
            opacity="0.84"
          />
          {mouthBreathOpen > 0.08 && (
            <ellipse
              cx="19.0"
              cy={(12.8 + mouthBreathOpen * 0.65).toFixed(2)}
              rx={(1.9 + mouthBreathOpen * 0.9).toFixed(2)}
              ry={(0.55 + mouthBreathOpen * 1.45).toFixed(2)}
              fill="#4A1A1E"
              opacity={(0.35 + mouthBreathOpen * 0.55).toFixed(2)}
            />
          )}
          <path
            d={`M 21.0,${(12.8 + mouthBreathOpen * 1.45).toFixed(2)} C 19.4,${(13.6 + mouthBreathOpen * 1.55).toFixed(2)} 17.6,${(13.6 + mouthBreathOpen * 1.25).toFixed(2)} 16.4,${(12.6 + mouthBreathOpen * 0.7).toFixed(2)} C 17.8,${(14.8 + mouthBreathOpen * 1.35).toFixed(2)} 19.6,${(15.6 + mouthBreathOpen * 1.45).toFixed(2)} 20.8,${(14.8 + mouthBreathOpen * 1.3).toFixed(2)} Z`}
            fill={lipTone}
            opacity="0.76"
          />
          <path
            d={`M 15.8,${(12.3 + mouthBreathOpen * 0.2).toFixed(2)} Q 18.8,${(13.0 + mouthBreathOpen * 0.9).toFixed(2)} 21.6,${(12.2 + mouthBreathOpen * 0.35).toFixed(2)}`}
            fill="none"
            stroke={lipLine}
            strokeWidth="1.0"
            strokeLinecap="round"
            opacity={(1 - mouthBreathOpen * 0.55).toFixed(2)}
          />

          {/* Detailed Hair Cap (matched closely to every gear hairStyle + dynamic cheek-framing sway!) */}
          <path
            d={
              isMaleBuzz
                ? 'M -19.5,-4 C -20.5,-22 -7,-30 6.5,-29 C 16,-28 20.5,-21 19.5,-13.5 C 14,-18 7,-19 0,-15 C -5,-12 -8,-6 -10,-2 C -14,-1 -17,0 -19.5,-4 Z'
                : isMaleSlick
                  ? 'M -20.5,-3 C -23,-26 -6,-35 9,-33 C 19,-32 24,-24 21,-13 C 16,-20 8,-21 1,-16 C -3,-13 -5,-6 -6,-1 C -9,-2 -10,-4 -12,-2 C -14,2 -14,7 -17,9 C -19,6 -20,1 -20.5,-3 Z'
                  : isMaleSpiky
                    ? 'M -20.5,-3 C -22,-22 -14,-28 -10,-33 L -4,-28 L 3,-35 L 9,-27 L 17,-31 C 21,-26 23,-20 21,-13 C 16,-19 8,-20 1,-16 C -3,-13 -5,-6 -6,-1 C -10,-1 -13,1 -16,7 C -19,4 -20,1 -20.5,-3 Z'
                    : isMale
                      ? 'M -20.5,-3 C -23,-24 -8,-33 7,-31 C 17,-30 23,-22 21,-13 C 16,-19 8,-20 1,-16 C -3,-13 -5,-6 -6,-1 C -9,-2 -10,-4 -12,-2 C -14,2 -14,7 -17,9 C -19,6 -20,1 -20.5,-3 Z'
                      : isLongFlowing || isBob || isHalfUp
                        ? 'M -20.5,-2 C -23,-23 -8,-32 7,-30 C 17,-29 22,-21 20,-13 C 15,-19 8,-20 2,-14 C -2,-9 -4,0 -2,14 C -3,18 -8,20 -13,18 C -17,14 -20,6 -20.5,-2 Z'
                        : 'M -20,-2 C -23,-23 -8,-32 7,-30 C 17,-29 22,-21 20,-13 C 15,-19 7,-20 0,-15 C -5,-10 -9,-2 -12,6 C -15,8 -17,7 -19,4 C -20,2 -20,0 -20,-2 Z'
            }
            fill={`url(#${uid}-hairGrad)`}
            stroke={hairDark}
            strokeWidth="1.0"
            strokeLinejoin="round"
          />
          {/* Subtle forward swaying cheek-framing lock for short chanel bob / long flowing / half-up */}
          {(isBob || isLongFlowing || isHalfUp) && (
            <g transform={`rotate(${(hairBounceDeg * 0.78).toFixed(1)} 8 -14)`}>
              <path
                d={
                  isBob
                    ? 'M 9,-15 C 12,-7 10,3 5,13 C 2,18 -1,22 -3,23 C -2,15 0,7 1,-1 C 1,-7 3,-12 9,-15 Z'
                    : 'M 10,-16 C 14,-8 12,4 7,16 C 4,24 1,30 -2,32 C 0,22 2,12 3,2 C 3,-6 4,-12 10,-16 Z'
                }
                fill={`url(#${uid}-hairGrad)`}
                stroke={hairDark}
                strokeWidth="0.7"
                opacity="0.92"
              />
            </g>
          )}
          {/* Sculpted bangs / curtain bangs matching gear hairStyle */}
          {hasBangs && (
            <path
              d="M 6,-26 C 16,-24 23,-17 22,-7 C 19,-9 15,-10 11,-12 C 8,-15 6,-20 6,-26 Z"
              fill={`url(#${uid}-hairGrad)`}
              stroke={hairDark}
              strokeWidth="0.85"
            />
          )}
          {/* Silky hair sheen highlight arc */}
          <path
            d="M -11,-22 C -1,-27 10,-25 16,-19"
            fill="none"
            stroke="rgba(255,255,255,0.28)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <path
            d="M -14,-16 C -6,-21 4,-20 10,-16"
            fill="none"
            stroke="rgba(255,255,255,0.16)"
            strokeWidth="1.4"
            strokeLinecap="round"
          />

          {/* Detailed Anatomical Ear oriented accurately for right-facing profile (helix rim BACK/-X, tragus FRONT/+X) */}
          <g transform={`translate(${isMale ? '-7.0' : '-6.6'} 1.2)`}>
            {/* Soft cast shadow behind ear separating ear cleanly from hair & neck */}
            <path
              d="M 1.4,-5.6 C -1.4,-7.8 -5.4,-5.8 -5.6,-0.6 C -5.8,4.0 -3.2,7.6 -0.2,7.8 C 2.0,7.9 3.0,6.2 2.4,4.2"
              fill={skinDeep}
              transform="translate(-1.0 0.9)"
              opacity="0.30"
            />
            {/* Outer ear shell: rounded posterior helix (LEFT/-X), fleshy lobe, straight anterior cheek edge */}
            <path
              d="M 1.8,-4.6 C 0.2,-7.0 -4.2,-6.8 -5.2,-2.4 C -6.0,1.2 -4.4,4.4 -2.8,6.2 C -1.6,7.6 0.6,7.8 1.6,6.2 C 2.2,5.2 2.2,3.4 2.4,2.0 C 2.8,1.2 2.8,0.2 2.0,-0.4 C 1.8,-1.6 2.0,-3.2 1.8,-4.6 Z"
              fill={`url(#${uid}-skinGrad)`}
              stroke={skinOutline}
              strokeWidth="1.0"
              strokeLinejoin="round"
            />
            {/* Outer helix rolled rim highlight */}
            <path
              d="M 0.2,-5.0 C -2.8,-5.4 -4.6,-3.2 -4.4,0.2 C -4.2,2.6 -3.2,4.4 -2.2,5.2"
              fill="none"
              stroke="rgba(255,255,255,0.34)"
              strokeWidth="1.05"
              strokeLinecap="round"
            />
            {/* Sculpted antihelix ridge & deep inner concha shadow bowl */}
            <path
              d="M 0.2,-3.4 C -2.2,-3.4 -3.2,-1.4 -2.8,1.2 C -2.5,3.0 -1.2,4.0 0.4,3.8"
              fill="none"
              stroke={skinDeep}
              strokeWidth="1.0"
              opacity="0.62"
              strokeLinecap="round"
            />
            <path
              d="M -1.8,-1.6 Q -2.2,0.4 -1.4,2.0"
              fill="none"
              stroke={skinShade}
              strokeWidth="0.9"
              opacity="0.52"
              strokeLinecap="round"
            />
            <ellipse cx="0.2" cy="1.2" rx="1.45" ry="2.0" fill={skinDeep} opacity="0.38" />
            {/* Anterior tragus bump & delicate earlobe crease */}
            <path
              d="M 1.4,-0.2 C 2.4,0.4 2.4,2.0 1.2,2.4"
              fill="none"
              stroke={skinOutline}
              strokeWidth="0.82"
              strokeLinecap="round"
            />
            <path
              d="M -1.0,4.6 Q 0.4,4.8 1.2,3.8"
              fill="none"
              stroke={skinDeep}
              strokeWidth="0.62"
              opacity="0.48"
              strokeLinecap="round"
            />
            {/* Clean earlobe attachment blending gently down into jaw ramus */}
            {!isMale && (
              <circle cx="-0.2" cy="5.8" r="1.4" fill="#FDE68A" stroke="#92400E" strokeWidth="0.52" />
            )}
          </g>
        </g>

        {/* NEAR LEG (sculpted quad, hamstring, calf & crisp studio rim contour lighting!) */}
        <g>
          <path
            d={nearThigh.path}
            fill={`url(#${uid}-pantsGrad)`}
            stroke={pantsOutline}
            strokeWidth="1.2"
          />
          <path
            d={nearThigh.path}
            fill="none"
            stroke="rgba(186,230,253,0.34)"
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
          <path
            d={nearThigh.highlightPath}
            fill="none"
            stroke="rgba(224,242,254,0.44)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <path
            d={nearThigh.shadowPath}
            fill="none"
            stroke="rgba(153,246,228,0.28)"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
          <path
            d={nearShin.path}
            fill={isMale ? `url(#${uid}-skinGrad)` : `url(#${uid}-pantsGrad)`}
            stroke={isMale ? skinOutline : pantsOutline}
            strokeWidth="1.2"
          />
          {!isMale && (
            <path
              d={nearShin.path}
              fill="none"
              stroke="rgba(186,230,253,0.32)"
              strokeWidth="1.4"
              strokeLinejoin="round"
            />
          )}
          <path
            d={nearShin.highlightPath}
            fill="none"
            stroke={isMale ? 'rgba(255,255,255,0.32)' : 'rgba(224,242,254,0.42)'}
            strokeWidth="2.0"
            strokeLinecap="round"
          />
          {!isMale && (
            <path
              d={nearShin.shadowPath}
              fill="none"
              stroke="rgba(153,246,228,0.30)"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          )}
          {/* Smooth organic kneecap highlight + very subtle cyan alignment dot */}
          <ellipse
            cx={(nearLegIK.joint.x + 2).toFixed(1)}
            cy={nearLegIK.joint.y.toFixed(1)}
            rx="5.5"
            ry="6.8"
            fill={isMale ? skinLit : pantsLit}
            opacity="0.28"
          />
          <circle
            cx={nearLegIK.joint.x}
            cy={nearLegIK.joint.y}
            r="2.4"
            fill="rgba(45,212,191,0.72)"
            stroke="rgba(15,23,42,0.55)"
            strokeWidth="0.8"
          />
          {renderShoe(nearLegIK.end, pose.nearHeelLift, false)}
        </g>

        {/* NEAR ARM (sculpted deltoid shoulder cap, athletic sleeve, biceps/triceps, forearm & articulated hand) */}
        <g>
          <path d={nearUpperArm.path} fill={`url(#${uid}-skinGrad)`} stroke={skinOutline} strokeWidth="1.15" />
          <path
            d={nearUpperArm.highlightPath}
            fill="none"
            stroke="rgba(255,255,255,0.32)"
            strokeWidth="1.9"
            strokeLinecap="round"
          />
          <path
            d={nearUpperArm.shadowPath}
            fill="none"
            stroke={skinShade}
            strokeWidth="2.0"
            opacity="0.46"
            strokeLinecap="round"
          />
          {/* Sculpted deltoid cap + athletic short sleeve hugging shoulder socket */}
          {renderSleeveCap(nearSh, nearArmIK.joint, false)}
          <path d={nearForeArm.path} fill={`url(#${uid}-skinGrad)`} stroke={skinOutline} strokeWidth="1.15" />
          <path
            d={nearForeArm.highlightPath}
            fill="none"
            stroke="rgba(255,255,255,0.30)"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
          {/* Soft seamless skin blend over elbow joint (replaces hard dot for natural anatomy) */}
          <ellipse
            cx={nearArmIK.joint.x}
            cy={nearArmIK.joint.y}
            rx={foreArmR0 * 0.92}
            ry={foreArmR0 * 0.92}
            fill={`url(#${uid}-skinGrad)`}
            opacity="0.72"
          />
          <circle
            cx={nearArmIK.joint.x + 0.4}
            cy={nearArmIK.joint.y + 0.4}
            r={foreArmR0 * 0.42}
            fill={skinShade}
            opacity="0.16"
          />
          {usesDumbbells
            ? renderDumbbell(nearArmIK.end, nearArmIK.joint, false)
            : renderHand(nearArmIK.end, nearArmIK.joint, false, Boolean(pose.fistMode))}
        </g>

        {/* Close floor-aligned athlete scaling group */}
        </g>
      </svg>
      {/* Subtle floating phase label overlay so SVG floor line aligns identically with Face.tsx */}
      {!compact && (
        <div className="absolute top-1.5 left-1/2 -translate-x-1/2 px-2.5 py-0.5 rounded bg-slate-950/76 border border-teal-500/40 text-[10px] font-bold uppercase tracking-wider text-teal-200 whitespace-nowrap pointer-events-none">
          {sportsPhase === 'awaiting-level'
            ? 'Posição Inicial · Escolha seu Nível'
            : `${setNumber && totalSets ? `Série ${setNumber}/${totalSets} · ` : ''}${
                sportsPhase === 'prep'
                  ? 'Explicando · Posição Inicial'
                  : sportsPhase === 'rest' || stCfg.activeExercise === 'rest'
                    ? 'Descanso Ativo'
                    : `${repNumber && targetReps ? `Rep ${repNumber}/${targetReps} · ` : ''}${pose.phaseLabel}`
              }${weightLabel ? ` · ${weightLabel}` : ''}`}
        </div>
      )}
    </div>
  );
};

export default React.memo(SportsSideView);
