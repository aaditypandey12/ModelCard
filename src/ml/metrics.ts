import { CalibrationBin, CurvePoint, ThresholdMetrics } from './types';

export function computeThresholdMetrics(
  yTrue: Uint8Array | (0 | 1)[],
  probs: number[],
  threshold: number
): ThresholdMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const actual = yTrue[i];
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 1 && pred === 0) fn++;
    else tn++;
  }

  const total = yTrue.length || 1;
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
  const balancedAccuracy = (recall + specificity) / 2;

  const denom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = denom > 0 ? (tp * tn - fp * fn) / denom : 0;

  return {
    threshold,
    tp,
    fp,
    fn,
    tn,
    accuracy,
    precision,
    recall,
    specificity,
    f1,
    fpr,
    balancedAccuracy,
    mcc,
    predictedPositiveRate: (tp + fp) / total,
  };
}

function downsampleCurve(points: CurvePoint[], maxPoints = 90): CurvePoint[] {
  if (points.length <= maxPoints) return points;
  const result: CurvePoint[] = [points[0]];
  const step = (points.length - 1) / (maxPoints - 1);
  for (let i = 1; i < maxPoints - 1; i++) {
    result.push(points[Math.round(i * step)]);
  }
  result.push(points[points.length - 1]);
  return result;
}

export function computeRocCurveAndAuc(
  yTrue: Uint8Array | (0 | 1)[],
  probs: number[]
): { rocCurve: CurvePoint[]; rocAuc: number } {
  const n = yTrue.length;
  const indices = Array.from({ length: n }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);

  let totalPos = 0;
  for (let i = 0; i < n; i++) totalPos += yTrue[i];
  const totalNeg = n - totalPos;

  if (totalPos === 0 || totalNeg === 0) {
    return {
      rocCurve: [
        { x: 0, y: 0, threshold: 1 },
        { x: 1, y: 1, threshold: 0 },
      ],
      rocAuc: 0.5,
    };
  }

  const fullPoints: CurvePoint[] = [{ x: 0, y: 0, threshold: 1 }];
  let tp = 0;
  let fp = 0;

  let i = 0;
  while (i < n) {
    const currentProb = probs[indices[i]];
    while (i < n && probs[indices[i]] === currentProb) {
      if (yTrue[indices[i]] === 1) tp++;
      else fp++;
      i++;
    }
    fullPoints.push({
      x: fp / totalNeg,
      y: tp / totalPos,
      threshold: currentProb,
    });
  }

  if (fullPoints[fullPoints.length - 1].x < 1 || fullPoints[fullPoints.length - 1].y < 1) {
    fullPoints.push({ x: 1, y: 1, threshold: 0 });
  }

  let auc = 0;
  for (let k = 1; k < fullPoints.length; k++) {
    const dx = fullPoints[k].x - fullPoints[k - 1].x;
    const avgY = (fullPoints[k].y + fullPoints[k - 1].y) / 2;
    auc += dx * avgY;
  }

  return {
    rocCurve: downsampleCurve(fullPoints, 95),
    rocAuc: auc,
  };
}

export function computePrCurveAndAuc(
  yTrue: Uint8Array | (0 | 1)[],
  probs: number[]
): { prCurve: CurvePoint[]; prAuc: number } {
  const n = yTrue.length;
  const indices = Array.from({ length: n }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);

  let totalPos = 0;
  for (let i = 0; i < n; i++) totalPos += yTrue[i];

  if (totalPos === 0) {
    return {
      prCurve: [
        { x: 0, y: 1, threshold: 1 },
        { x: 1, y: 0, threshold: 0 },
      ],
      prAuc: 0,
    };
  }

  const fullPoints: CurvePoint[] = [{ x: 0, y: 1, threshold: 1 }];
  let tp = 0;
  let fp = 0;
  let ap = 0;
  let prevRecall = 0;

  let i = 0;
  while (i < n) {
    const currentProb = probs[indices[i]];
    while (i < n && probs[indices[i]] === currentProb) {
      if (yTrue[indices[i]] === 1) tp++;
      else fp++;
      i++;
    }
    const recall = tp / totalPos;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
    ap += (recall - prevRecall) * precision;
    prevRecall = recall;
    fullPoints.push({ x: recall, y: precision, threshold: currentProb });
  }

  return {
    prCurve: downsampleCurve(fullPoints, 95),
    prAuc: ap,
  };
}

export function computeCalibrationAndLoss(
  yTrue: Uint8Array | (0 | 1)[],
  probs: number[],
  numBins = 8
): { calibrationBins: CalibrationBin[]; brierScore: number; logLoss: number } {
  const n = yTrue.length || 1;
  let brier = 0;
  let logLoss = 0;
  const eps = 1e-12;

  const binSums = new Array(numBins).fill(0);
  const binPos = new Array(numBins).fill(0);
  const binCounts = new Array(numBins).fill(0);

  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, probs[i]));
    const y = yTrue[i];
    brier += (p - y) * (p - y);
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));

    const binIdx = Math.min(numBins - 1, Math.floor(p * numBins));
    binSums[binIdx] += p;
    binPos[binIdx] += y;
    binCounts[binIdx] += 1;
  }

  const calibrationBins: CalibrationBin[] = [];
  for (let b = 0; b < numBins; b++) {
    const low = Math.round((b / numBins) * 100);
    const high = Math.round(((b + 1) / numBins) * 100);
    if (binCounts[b] > 0) {
      calibrationBins.push({
        binLabel: `${low}–${high}%`,
        meanPredicted: binSums[b] / binCounts[b],
        empiricalPositiveRate: binPos[b] / binCounts[b],
        count: binCounts[b],
      });
    }
  }

  return {
    calibrationBins,
    brierScore: brier / n,
    logLoss: logLoss / n,
  };
}

export function findOptimalF1Threshold(
  yTrue: Uint8Array | (0 | 1)[],
  probs: number[]
): { threshold: number; metrics: ThresholdMetrics } {
  let bestThreshold = 0.5;
  let bestMetrics = computeThresholdMetrics(yTrue, probs, 0.5);

  for (let t = 5; t <= 95; t++) {
    const thresh = t / 100;
    const m = computeThresholdMetrics(yTrue, probs, thresh);
    if (m.f1 > bestMetrics.f1) {
      bestMetrics = m;
      bestThreshold = thresh;
    }
  }

  return { threshold: bestThreshold, metrics: bestMetrics };
}
