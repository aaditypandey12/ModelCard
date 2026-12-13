import { createRng, prepareStratifiedDataset } from './dataset';
import {
  computeCalibrationAndLoss,
  computePrCurveAndAuc,
  computeRocCurveAndAuc,
  computeThresholdMetrics,
  findOptimalF1Threshold,
} from './metrics';
import {
  EvaluationRunResult,
  FeatureImportanceItem,
  FeatureScope,
  ImbalanceStrategy,
  ModelEvaluation,
  SamplePredictionRow,
} from './types';

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

interface TrainingData {
  x: Float64Array[];
  y: Uint8Array;
  weights: Float64Array;
  posWeight: number;
  negWeight: number;
}

function buildTrainingData(
  xTrain: Float64Array[],
  yTrain: Uint8Array,
  strategy: ImbalanceStrategy,
  seed = 101
): TrainingData {
  const n = xTrain.length;
  let posCount = 0;
  for (let i = 0; i < n; i++) posCount += yTrain[i];
  const negCount = n - posCount;

  if (strategy === 'unweighted') {
    const weights = new Float64Array(n).fill(1);
    return { x: xTrain, y: yTrain, weights, posWeight: 1, negWeight: 1 };
  }

  if (strategy === 'balanced_weights') {
    const posWeight = n / (2 * Math.max(1, posCount));
    const negWeight = n / (2 * Math.max(1, negCount));
    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      weights[i] = yTrain[i] === 1 ? posWeight : negWeight;
    }
    return { x: xTrain, y: yTrain, weights, posWeight, negWeight };
  }

  // SMOTE-style minority oversampling to 1:1 class ratio
  const rng = createRng(seed);
  const posIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (yTrain[i] === 1) posIndices.push(i);
  }

  const dim = xTrain[0].length;
  // Precompute 5 nearest minority neighbors for each minority sample
  const knnMap: number[][] = posIndices.map((idxA, posIdxA) => {
    const dists: { idx: number; d: number }[] = [];
    const vecA = xTrain[idxA];
    for (let j = 0; j < posIndices.length; j++) {
      if (j === posIdxA) continue;
      const vecB = xTrain[posIndices[j]];
      let dist = 0;
      for (let d = 0; d < dim; d++) {
        const diff = vecA[d] - vecB[d];
        dist += diff * diff;
      }
      dists.push({ idx: posIndices[j], d: dist });
    }
    dists.sort((a, b) => a.d - b.d);
    return dists.slice(0, 5).map((item) => item.idx);
  });

  const needed = Math.max(0, negCount - posCount);
  const resampledX: Float64Array[] = [...xTrain];
  const resampledY: number[] = Array.from(yTrain);

  for (let s = 0; s < needed; s++) {
    const basePosIdx = Math.floor(rng() * posIndices.length);
    const sampleA = xTrain[posIndices[basePosIdx]];
    const neighbors = knnMap[basePosIdx];
    const neighborIdx = neighbors[Math.floor(rng() * neighbors.length)] ?? posIndices[basePosIdx];
    const sampleB = xTrain[neighborIdx];
    const alpha = rng();

    const synthetic = new Float64Array(dim);
    for (let d = 0; d < dim; d++) {
      synthetic[d] = sampleA[d] + alpha * (sampleB[d] - sampleA[d]);
    }
    resampledX.push(synthetic);
    resampledY.push(1);
  }

  const totalResampled = resampledX.length;
  const weights = new Float64Array(totalResampled).fill(1);
  return {
    x: resampledX,
    y: new Uint8Array(resampledY),
    weights,
    posWeight: 1,
    negWeight: 1,
  };
}

// ============================================================================
// 1. Weighted L2-Regularized Logistic Regression (Adam Optimizer)
// ============================================================================
function trainLogisticRegression(
  train: TrainingData,
  xTest: Float64Array[],
  featureNames: string[]
): {
  probs: number[];
  importances: FeatureImportanceItem[];
  trainTimeMs: number;
} {
  const t0 = performance.now();
  const n = train.x.length;
  const dim = featureNames.length;
  const w = new Float64Array(dim);
  let bias = 0;

  const mW = new Float64Array(dim);
  const vW = new Float64Array(dim);
  let mB = 0;
  let vB = 0;

  const lr = 0.06;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const l2Lambda = 1.0 / n;
  const epochs = 220;

  let totalWeight = 0;
  for (let i = 0; i < n; i++) totalWeight += train.weights[i];

  const gradW = new Float64Array(dim);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    gradW.fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = train.x[i];
      let z = bias;
      for (let j = 0; j < dim; j++) {
        z += w[j] * xi[j];
      }
      const p = sigmoid(z);
      const err = (p - train.y[i]) * train.weights[i];
      gradB += err;
      for (let j = 0; j < dim; j++) {
        if (xi[j] !== 0) {
          gradW[j] += err * xi[j];
        }
      }
    }

    const b1Pow = 1 - Math.pow(beta1, epoch);
    const b2Pow = 1 - Math.pow(beta2, epoch);

    const gB = gradB / totalWeight;
    mB = beta1 * mB + (1 - beta1) * gB;
    vB = beta2 * vB + (1 - beta2) * gB * gB;
    bias -= (lr * (mB / b1Pow)) / (Math.sqrt(vB / b2Pow) + eps);

    for (let j = 0; j < dim; j++) {
      const g = gradW[j] / totalWeight + l2Lambda * w[j];
      mW[j] = beta1 * mW[j] + (1 - beta1) * g;
      vW[j] = beta2 * vW[j] + (1 - beta2) * g * g;
      w[j] -= (lr * (mW[j] / b1Pow)) / (Math.sqrt(vW[j] / b2Pow) + eps);
    }
  }

  const probs = xTest.map((xi) => {
    let z = bias;
    for (let j = 0; j < dim; j++) z += w[j] * xi[j];
    return sigmoid(z);
  });

  const absSum = w.reduce((acc, val) => acc + Math.abs(val), 0) || 1;
  const importances: FeatureImportanceItem[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: Math.abs(w[j]) / absSum,
      direction: (w[j] >= 0 ? 'positive' : 'negative') as 'positive' | 'negative',
    }))
    .sort((a, b) => b.importance - a.importance);

  return { probs, importances, trainTimeMs: performance.now() - t0 };
}

// ============================================================================
// 2. Shared Fast Quantile Tree Builder for Random Forest & Gradient Boosting
// ============================================================================
interface TreeNode {
  isLeaf: boolean;
  featureIdx: number;
  threshold: number;
  value: number;
  left?: TreeNode;
  right?: TreeNode;
}

function predictTree(node: TreeNode, x: Float64Array): number {
  let curr: TreeNode = node;
  while (!curr.isLeaf) {
    curr = x[curr.featureIdx] <= curr.threshold ? curr.left! : curr.right!;
  }
  return curr.value;
}

function buildCandidateThresholds(
  x: Float64Array[],
  dim: number,
  numQuantiles = 8
): number[][] {
  const candidates: number[][] = [];
  const sampleStep = Math.max(1, Math.floor(x.length / 450));

  for (let f = 0; f < dim; f++) {
    const vals: number[] = [];
    for (let i = 0; i < x.length; i += sampleStep) {
      vals.push(x[i][f]);
    }
    vals.sort((a, b) => a - b);
    const minVal = vals[0];
    const maxVal = vals[vals.length - 1];
    if (minVal === maxVal) {
      candidates.push([]);
      continue;
    }
    // Check if binary indicator (0/1)
    let isBinary = true;
    for (let k = 0; k < vals.length; k++) {
      if (vals[k] !== 0 && vals[k] !== 1) {
        isBinary = false;
        break;
      }
    }
    if (isBinary) {
      candidates.push([0.5]);
      continue;
    }

    const thresholds: number[] = [];
    for (let q = 1; q < numQuantiles; q++) {
      const idx = Math.floor((q / numQuantiles) * (vals.length - 1));
      const t = vals[idx];
      if (thresholds.length === 0 || Math.abs(t - thresholds[thresholds.length - 1]) > 1e-6) {
        thresholds.push(t);
      }
    }
    candidates.push(thresholds);
  }
  return candidates;
}

// ============================================================================
// 2a. Balanced Random Forest (Weighted Gini CART Ensemble)
// ============================================================================
function trainRandomForest(
  train: TrainingData,
  xTest: Float64Array[],
  featureNames: string[],
  candidates: number[][],
  seed = 777
): {
  probs: number[];
  importances: FeatureImportanceItem[];
  trainTimeMs: number;
} {
  const t0 = performance.now();
  const n = train.x.length;
  const dim = featureNames.length;
  const nTrees = 36;
  const maxDepth = 7;
  const minSamplesLeaf = 8;
  const mtry = Math.max(6, Math.floor(Math.sqrt(dim)) + 1);
  const rng = createRng(seed);

  const featureGain = new Float64Array(dim);

  const buildRfNode = (
    indices: number[],
    depth: number
  ): TreeNode => {
    let sumW = 0;
    let sumPosW = 0;
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      const w = train.weights[idx];
      sumW += w;
      if (train.y[idx] === 1) sumPosW += w;
    }

    const prob = sumW > 0 ? sumPosW / sumW : 0;
    if (
      depth >= maxDepth ||
      indices.length < minSamplesLeaf * 2 ||
      prob <= 0.001 ||
      prob >= 0.999
    ) {
      return { isLeaf: true, featureIdx: -1, threshold: 0, value: prob };
    }

    const parentGini = 1 - prob * prob - (1 - prob) * (1 - prob);

    // Sample mtry features without replacement
    const selectedFeatures: number[] = [];
    const pool = Array.from({ length: dim }, (_, i) => i);
    for (let m = 0; m < mtry && pool.length > 0; m++) {
      const pick = Math.floor(rng() * pool.length);
      selectedFeatures.push(pool[pick]);
      pool[pick] = pool[pool.length - 1];
      pool.pop();
    }

    let bestGain = 1e-6;
    let bestFeat = -1;
    let bestThresh = 0;

    for (let fIdx = 0; fIdx < selectedFeatures.length; fIdx++) {
      const f = selectedFeatures[fIdx];
      const threshList = candidates[f];
      if (!threshList || threshList.length === 0) continue;

      for (let tIdx = 0; tIdx < threshList.length; tIdx++) {
        const thresh = threshList[tIdx];
        let leftW = 0;
        let leftPosW = 0;
        let leftCount = 0;

        for (let k = 0; k < indices.length; k++) {
          const idx = indices[k];
          if (train.x[idx][f] <= thresh) {
            const w = train.weights[idx];
            leftW += w;
            if (train.y[idx] === 1) leftPosW += w;
            leftCount++;
          }
        }

        const rightCount = indices.length - leftCount;
        if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

        const rightW = sumW - leftW;
        if (leftW <= 0 || rightW <= 0) continue;

        const leftP = leftPosW / leftW;
        const rightP = (sumPosW - leftPosW) / rightW;
        const leftGini = 1 - leftP * leftP - (1 - leftP) * (1 - leftP);
        const rightGini = 1 - rightP * rightP - (1 - rightP) * (1 - rightP);

        const weightedChildGini = (leftW / sumW) * leftGini + (rightW / sumW) * rightGini;
        const gain = sumW * (parentGini - weightedChildGini);

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
        }
      }
    }

    if (bestFeat === -1) {
      return { isLeaf: true, featureIdx: -1, threshold: 0, value: prob };
    }

    featureGain[bestFeat] += bestGain;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      if (train.x[idx][bestFeat] <= bestThresh) leftIdx.push(idx);
      else rightIdx.push(idx);
    }

    return {
      isLeaf: false,
      featureIdx: bestFeat,
      threshold: bestThresh,
      value: prob,
      left: buildRfNode(leftIdx, depth + 1),
      right: buildRfNode(rightIdx, depth + 1),
    };
  };

  const trees: TreeNode[] = [];
  for (let t = 0; t < nTrees; t++) {
    const bag = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      bag[i] = Math.floor(rng() * n);
    }
    trees.push(buildRfNode(bag, 0));
  }

  const probs = xTest.map((xi) => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictTree(trees[t], xi);
    }
    return sum / trees.length;
  });

  const totalImp = featureGain.reduce((a, b) => a + b, 0) || 1;
  const importances: FeatureImportanceItem[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: featureGain[j] / totalImp,
      direction: 'mixed' as const,
    }))
    .sort((a, b) => b.importance - a.importance);

  return { probs, importances, trainTimeMs: performance.now() - t0 };
}

// ============================================================================
// 2b. Weighted Gradient Boosted Decision Trees (2nd-Order Log-Loss Boosting)
// ============================================================================
function trainGradientBoosting(
  train: TrainingData,
  xTest: Float64Array[],
  featureNames: string[],
  candidates: number[][],
  seed = 999
): {
  probs: number[];
  importances: FeatureImportanceItem[];
  trainTimeMs: number;
} {
  const t0 = performance.now();
  const n = train.x.length;
  const dim = featureNames.length;
  const nEstimators = 45;
  const maxDepth = 3;
  const minSamplesLeaf = 10;
  const learningRate = 0.09;
  const l2Reg = 2.5;
  const rng = createRng(seed);

  let sumPosW = 0;
  let sumNegW = 0;
  for (let i = 0; i < n; i++) {
    if (train.y[i] === 1) sumPosW += train.weights[i];
    else sumNegW += train.weights[i];
  }
  const baseScore = Math.log(Math.max(1e-6, sumPosW) / Math.max(1e-6, sumNegW));

  const rawScores = new Float64Array(n).fill(baseScore);
  const grads = new Float64Array(n);
  const hess = new Float64Array(n);
  const featureGain = new Float64Array(dim);
  const trees: TreeNode[] = [];

  const buildGbNode = (indices: number[], depth: number): TreeNode => {
    let sumG = 0;
    let sumH = 0;
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      sumG += grads[idx];
      sumH += hess[idx];
    }

    const leafVal = -sumG / (sumH + l2Reg);
    if (depth >= maxDepth || indices.length < minSamplesLeaf * 2) {
      return { isLeaf: true, featureIdx: -1, threshold: 0, value: leafVal };
    }

    const parentScore = (sumG * sumG) / (sumH + l2Reg);
    let bestGain = 1e-4;
    let bestFeat = -1;
    let bestThresh = 0;

    for (let f = 0; f < dim; f++) {
      const threshList = candidates[f];
      if (!threshList || threshList.length === 0) continue;

      for (let tIdx = 0; tIdx < threshList.length; tIdx++) {
        const thresh = threshList[tIdx];
        let leftG = 0;
        let leftH = 0;
        let leftCount = 0;

        for (let k = 0; k < indices.length; k++) {
          const idx = indices[k];
          if (train.x[idx][f] <= thresh) {
            leftG += grads[idx];
            leftH += hess[idx];
            leftCount++;
          }
        }

        const rightCount = indices.length - leftCount;
        if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

        const rightG = sumG - leftG;
        const rightH = sumH - leftH;
        const gain =
          0.5 *
          ((leftG * leftG) / (leftH + l2Reg) +
            (rightG * rightG) / (rightH + l2Reg) -
            parentScore);

        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
        }
      }
    }

    if (bestFeat === -1) {
      return { isLeaf: true, featureIdx: -1, threshold: 0, value: leafVal };
    }

    featureGain[bestFeat] += bestGain;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      if (train.x[idx][bestFeat] <= bestThresh) leftIdx.push(idx);
      else rightIdx.push(idx);
    }

    return {
      isLeaf: false,
      featureIdx: bestFeat,
      threshold: bestThresh,
      value: leafVal,
      left: buildGbNode(leftIdx, depth + 1),
      right: buildGbNode(rightIdx, depth + 1),
    };
  };

  for (let m = 0; m < nEstimators; m++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawScores[i]);
      const w = train.weights[i];
      grads[i] = w * (p - train.y[i]);
      hess[i] = Math.max(1e-6, w * p * (1 - p));
    }

    // 85% row subsample per boosting iteration
    const subIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      if (rng() < 0.85) subIndices.push(i);
    }

    const tree = buildGbNode(subIndices, 0);
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      rawScores[i] += learningRate * predictTree(tree, train.x[i]);
    }
  }

  const probs = xTest.map((xi) => {
    let score = baseScore;
    for (let m = 0; m < trees.length; m++) {
      score += learningRate * predictTree(trees[m], xi);
    }
    return sigmoid(score);
  });

  const totalImp = featureGain.reduce((a, b) => a + b, 0) || 1;
  const importances: FeatureImportanceItem[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: featureGain[j] / totalImp,
      direction: 'mixed' as const,
    }))
    .sort((a, b) => b.importance - a.importance);

  return { probs, importances, trainTimeMs: performance.now() - t0 };
}

function buildModelEvaluation(
  id: ModelEvaluation['id'],
  name: string,
  shortName: string,
  sklearnEquivalent: string,
  family: string,
  color: string,
  colorMuted: string,
  strategy: ImbalanceStrategy,
  hyperparameters: { label: string; value: string }[],
  strengths: string[],
  limitations: string[],
  yTest: Uint8Array,
  probs: number[],
  importances: FeatureImportanceItem[],
  trainTimeMs: number
): ModelEvaluation {
  const { rocCurve, rocAuc } = computeRocCurveAndAuc(yTest, probs);
  const { prCurve, prAuc } = computePrCurveAndAuc(yTest, probs);
  const { calibrationBins, brierScore, logLoss } = computeCalibrationAndLoss(yTest, probs);
  const metricsAtDefault = computeThresholdMetrics(yTest, probs, 0.5);
  const { threshold: optimalF1Threshold, metrics: metricsAtOptimalF1 } = findOptimalF1Threshold(
    yTest,
    probs
  );

  const strategyNote =
    strategy === 'balanced_weights'
      ? 'Inverse-frequency class weighting (w₁ ≈ 4.34, w₀ ≈ 0.57)'
      : strategy === 'smote_oversampling'
        ? 'SMOTE synthetic minority oversampling (1:1 training balance)'
        : 'Unweighted baseline (no class-imbalance correction)';

  return {
    id,
    name,
    shortName,
    sklearnEquivalent,
    family,
    color,
    colorMuted,
    trainingTimeMs: Math.round(trainTimeMs),
    hyperparameters,
    imbalanceHandlingNote: strategyNote,
    rocAuc,
    prAuc,
    brierScore,
    logLoss,
    rocCurve,
    prCurve,
    calibrationBins,
    probabilities: probs,
    optimalF1Threshold,
    metricsAtDefault,
    metricsAtOptimalF1,
    featureImportances: importances.slice(0, 10),
    strengths,
    limitations,
  };
}

export function runFullEvaluation(
  strategy: ImbalanceStrategy,
  featureScope: FeatureScope
): EvaluationRunResult {
  const startAll = performance.now();
  const dataset = prepareStratifiedDataset(featureScope);
  const trainData = buildTrainingData(dataset.xTrain, dataset.yTrain, strategy, 101);
  const candidates = buildCandidateThresholds(trainData.x, dataset.featureNames.length, 8);

  const lrResult = trainLogisticRegression(trainData, dataset.xTest, dataset.featureNames);
  const rfResult = trainRandomForest(trainData, dataset.xTest, dataset.featureNames, candidates, 777);
  const gbResult = trainGradientBoosting(trainData, dataset.xTest, dataset.featureNames, candidates, 999);

  const lrEval = buildModelEvaluation(
    'logistic_regression',
    'Weighted Logistic Regression',
    'Logistic Reg.',
    `LogisticRegression(C=1.0, class_weight=${strategy === 'balanced_weights' ? "'balanced'" : 'None'})`,
    'Linear Generalized Model',
    '#B45309',
    '#FEF3C7',
    strategy,
    [
      { label: 'Regularization', value: 'L2 (C = 1.0)' },
      { label: 'Optimizer', value: 'Adam (220 epochs)' },
      { label: 'Features', value: `${dataset.featureNames.length} scaled/encoded` },
      { label: 'Imbalance Mode', value: strategy.replace('_', ' ') },
    ],
    [
      'Produces smooth, interpretable linear log-odds weights per feature',
      'Fastest inference and minimal variance on rare categorical segments',
      'Highly transparent coefficient direction (+/-) for regulatory audits',
    ],
    [
      'Cannot model non-linear feature interactions (e.g., age × balance × month)',
      'Class weighting shifts predicted probabilities upward toward 0.5',
    ],
    dataset.yTest,
    lrResult.probs,
    lrResult.importances,
    lrResult.trainTimeMs
  );

  const rfEval = buildModelEvaluation(
    'random_forest',
    'Balanced Random Forest',
    'Random Forest',
    `RandomForestClassifier(n_estimators=36, max_depth=7, class_weight=${strategy === 'balanced_weights' ? "'balanced_subsample'" : 'None'})`,
    'Bagged Decision Tree Ensemble',
    '#1D4ED8',
    '#DBEAFE',
    strategy,
    [
      { label: 'Estimators', value: '36 CART trees' },
      { label: 'Max Depth', value: '7 levels' },
      { label: 'Min Leaf Size', value: '8 samples' },
      { label: 'Split Criterion', value: 'Weighted Gini' },
    ],
    [
      'Captures non-linear interactions across demographics, balance, and prior campaign history',
      'Bootstrap aggregation resists overfitting on noisy tabular outliers',
      'Produces well-separated probability distributions across risk deciles',
    ],
    [
      'Individual tree paths are less immediately explainable than linear coefficients',
      'Requires probability threshold tuning when calibrated under heavy class weighting',
    ],
    dataset.yTest,
    rfResult.probs,
    rfResult.importances,
    rfResult.trainTimeMs
  );

  const gbEval = buildModelEvaluation(
    'gradient_boosting',
    'Weighted Gradient Boosting',
    'Gradient Boost',
    `HistGradientBoostingClassifier(max_iter=45, max_depth=3, learning_rate=0.09)`,
    'Boosted Tree Ensemble',
    '#0F766E',
    '#CCFBF1',
    strategy,
    [
      { label: 'Boosting Rounds', value: '45 trees' },
      { label: 'Tree Depth', value: '3 (interaction order)' },
      { label: 'Learning Rate', value: '0.09 (L2 = 2.5)' },
      { label: 'Objective', value: 'Weighted Log-Loss' },
    ],
    [
      'Iteratively corrects hard-to-classify minority border cases via weighted gradients',
      'Typically achieves top ROC-AUC and Precision-Recall ranking discrimination',
      'Natural handling of skewed numeric features like account balance and pdays',
    ],
    [
      'More sensitive to hyperparameter tuning and extreme minority weights',
      'Higher training complexity than linear models',
    ],
    dataset.yTest,
    gbResult.probs,
    gbResult.importances,
    gbResult.trainTimeMs
  );

  const models = [gbEval, rfEval, lrEval];

  const samplePredictions: SamplePredictionRow[] = dataset.testRecords.map((record, i) => ({
    record,
    actual: dataset.yTest[i] as 0 | 1,
    predictions: {
      logistic_regression: lrResult.probs[i],
      random_forest: rfResult.probs[i],
      gradient_boosting: gbResult.probs[i],
    },
  }));

  return {
    strategy,
    featureScope,
    datasetSummary: dataset.summary,
    models,
    testRecords: dataset.testRecords,
    testLabels: Array.from(dataset.yTest) as (0 | 1)[],
    samplePredictions,
    totalTrainTimeMs: Math.round(performance.now() - startAll),
  };
}
