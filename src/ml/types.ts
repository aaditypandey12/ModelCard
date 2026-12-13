export type ImbalanceStrategy = 'balanced_weights' | 'smote_oversampling' | 'unweighted';
export type FeatureScope = 'pre_call' | 'all_features';

export interface BankRecord {
  id: number;
  age: number;
  job: string;
  marital: string;
  education: string;
  defaultCredit: 'yes' | 'no';
  balance: number;
  housing: 'yes' | 'no';
  loan: 'yes' | 'no';
  contact: string;
  day: number;
  month: string;
  duration: number;
  campaign: number;
  pdays: number;
  previous: number;
  poutcome: string;
  y: 0 | 1;
}

export interface DatasetSummary {
  name: string;
  source: string;
  totalRows: number;
  trainRows: number;
  testRows: number;
  positiveCount: number;
  negativeCount: number;
  positiveRate: number;
  imbalanceRatio: number;
  featureCountRaw: number;
  featureCountEncoded: number;
  trainPositiveCount: number;
  testPositiveCount: number;
  numericDistributions: {
    feature: string;
    label: string;
    negMean: number;
    posMean: number;
    negMedian: number;
    posMedian: number;
  }[];
  categoricalRates: {
    feature: string;
    label: string;
    categories: { name: string; count: number; positiveRate: number }[];
  }[];
}

export interface ConfusionCounts {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface ThresholdMetrics extends ConfusionCounts {
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  fpr: number;
  balancedAccuracy: number;
  mcc: number;
  predictedPositiveRate: number;
}

export interface CurvePoint {
  x: number; // FPR for ROC, Recall for PR
  y: number; // TPR for ROC, Precision for PR
  threshold: number;
}

export interface CalibrationBin {
  binLabel: string;
  meanPredicted: number;
  empiricalPositiveRate: number;
  count: number;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
  direction?: 'positive' | 'negative' | 'mixed';
}

export interface ModelEvaluation {
  id: 'logistic_regression' | 'random_forest' | 'gradient_boosting';
  name: string;
  shortName: string;
  sklearnEquivalent: string;
  family: string;
  color: string;
  colorMuted: string;
  trainingTimeMs: number;
  hyperparameters: { label: string; value: string }[];
  imbalanceHandlingNote: string;
  rocAuc: number;
  prAuc: number;
  brierScore: number;
  logLoss: number;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  calibrationBins: CalibrationBin[];
  probabilities: number[];
  optimalF1Threshold: number;
  metricsAtDefault: ThresholdMetrics;
  metricsAtOptimalF1: ThresholdMetrics;
  featureImportances: FeatureImportanceItem[];
  strengths: string[];
  limitations: string[];
}

export interface BusinessAssumptions {
  contactCostUsd: number;
  conversionValueUsd: number;
}

export interface SamplePredictionRow {
  record: BankRecord;
  actual: 0 | 1;
  predictions: Record<ModelEvaluation['id'], number>;
}

export interface EvaluationRunResult {
  strategy: ImbalanceStrategy;
  featureScope: FeatureScope;
  datasetSummary: DatasetSummary;
  models: ModelEvaluation[];
  testRecords: BankRecord[];
  testLabels: (0 | 1)[];
  samplePredictions: SamplePredictionRow[];
  totalTrainTimeMs: number;
}
