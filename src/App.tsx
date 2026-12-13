import { useEffect, useMemo, useState } from 'react';
import { ConfusionMatrixGrid } from './components/ConfusionMatrixCard';
import { DatasetAndPipelineView } from './components/DatasetAndPipelineView';
import { MetricsComparisonTable } from './components/MetricsComparisonTable';
import { ModelCardsAndAnalysis } from './components/ModelCardsAndAnalysis';
import { RocPrCharts } from './components/RocPrCharts';
import { ThresholdTradeoffPanel } from './components/ThresholdTradeoffPanel';
import { computeThresholdMetrics } from './ml/metrics';
import { runFullEvaluation } from './ml/models';
import {
  BusinessAssumptions,
  EvaluationRunResult,
  FeatureScope,
  ImbalanceStrategy,
  ModelEvaluation,
  ThresholdMetrics,
} from './ml/types';

export default function App() {
  const [strategy, setStrategy] = useState<ImbalanceStrategy>('balanced_weights');
  const [featureScope, setFeatureScope] = useState<FeatureScope>('pre_call');
  const [threshold, setThreshold] = useState<number>(0.5);
  const [selectedModelId, setSelectedModelId] =
    useState<ModelEvaluation['id']>('gradient_boosting');
  const [assumptions, setAssumptions] = useState<BusinessAssumptions>({
    contactCostUsd: 12,
    conversionValueUsd: 180,
  });

  const [evaluation, setEvaluation] = useState<EvaluationRunResult | null>(null);
  const [isTraining, setIsTraining] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    setIsTraining(true);
    setErrorMessage(null);
    const timer = window.setTimeout(() => {
      try {
        const result = runFullEvaluation(strategy, featureScope);
        setEvaluation(result);
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Failed to train models.');
      } finally {
        setIsTraining(false);
      }
    }, 16);
    return () => window.clearTimeout(timer);
  }, [strategy, featureScope]);

  const metricsByModel = useMemo(() => {
    const map = {} as Record<ModelEvaluation['id'], ThresholdMetrics>;
    if (!evaluation) return map;
    for (const model of evaluation.models) {
      map[model.id] = computeThresholdMetrics(
        evaluation.testLabels,
        model.probabilities,
        threshold
      );
    }
    return map;
  }, [evaluation, threshold]);

  const handleExportReport = () => {
    if (!evaluation) return;
    const lines: string[] = [
      `# Model Card Evaluation Report — UCI Bank Marketing`,
      ``,
      `- **Dataset**: ${evaluation.datasetSummary.name} (${evaluation.datasetSummary.totalRows} rows, ${(evaluation.datasetSummary.positiveRate * 100).toFixed(2)}% positive minority class)`,
      `- **Split**: Stratified 80/20 (${evaluation.datasetSummary.trainRows} train / ${evaluation.datasetSummary.testRows} test)`,
      `- **Imbalance Handling**: ${strategy}`,
      `- **Feature Scope**: ${featureScope === 'pre_call' ? 'Pre-call features only (leakage-free)' : 'All 16 features (including duration)'}`,
      `- **Evaluation Threshold (τ)**: ${threshold.toFixed(2)}`,
      ``,
      `## Metrics Comparison`,
      `| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Accuracy | Net Value ($) |`,
      `| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`,
    ];

    for (const model of evaluation.models) {
      const m = metricsByModel[model.id];
      const net =
        m.tp * assumptions.conversionValueUsd - (m.tp + m.fp) * assumptions.contactCostUsd;
      lines.push(
        `| ${model.name} | ${(m.precision * 100).toFixed(1)}% | ${(m.recall * 100).toFixed(1)}% | ${m.f1.toFixed(3)} | ${model.rocAuc.toFixed(3)} | ${model.prAuc.toFixed(3)} | ${(m.accuracy * 100).toFixed(1)}% | $${net.toLocaleString()} |`
      );
    }

    lines.push(
      ``,
      `## Confusion Matrices (TP / FP / FN / TN)`,
      ...evaluation.models.map((model) => {
        const m = metricsByModel[model.id];
        return `- **${model.name}**: TP=${m.tp}, FP=${m.fp}, FN=${m.fn}, TN=${m.tn}`;
      })
    );

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `model_card_evaluation_${strategy}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const summaryKpis = useMemo(() => {
    if (!evaluation) return null;
    const topRoc = [...evaluation.models].sort((a, b) => b.rocAuc - a.rocAuc)[0];
    const topF1 = [...evaluation.models].sort(
      (a, b) => metricsByModel[b.id].f1 - metricsByModel[a.id].f1
    )[0];
    const topValue = [...evaluation.models].sort((a, b) => {
      const ma = metricsByModel[a.id];
      const mb = metricsByModel[b.id];
      const va = ma.tp * assumptions.conversionValueUsd - (ma.tp + ma.fp) * assumptions.contactCostUsd;
      const vb = mb.tp * assumptions.conversionValueUsd - (mb.tp + mb.fp) * assumptions.contactCostUsd;
      return vb - va;
    })[0];
    const topValM = metricsByModel[topValue.id];
    const topNet =
      topValM.tp * assumptions.conversionValueUsd -
      (topValM.tp + topValM.fp) * assumptions.contactCostUsd;

    return { topRoc, topF1, topValue, topNet };
  }, [evaluation, metricsByModel, assumptions]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Three-Zone Top Bar */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            ModelCard Eval
          </a>

          <nav
            aria-label="Dashboard sections"
            className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
          >
            <a
              href="#overview"
              className="hover:text-slate-900 hover:underline underline-offset-4 whitespace-nowrap shrink-0 transition-colors"
            >
              Overview
            </a>
            <a
              href="#matrices-roc"
              className="hover:text-slate-900 hover:underline underline-offset-4 whitespace-nowrap shrink-0 transition-colors"
            >
              Matrices &amp; ROC
            </a>
            <a
              href="#metrics-table"
              className="hover:text-slate-900 hover:underline underline-offset-4 whitespace-nowrap shrink-0 transition-colors"
            >
              Metrics Table
            </a>
            <a
              href="#model-cards"
              className="hover:text-slate-900 hover:underline underline-offset-4 whitespace-nowrap shrink-0 transition-colors"
            >
              Model Cards
            </a>
            <a
              href="#dataset-code"
              className="hover:text-slate-900 hover:underline underline-offset-4 whitespace-nowrap shrink-0 transition-colors"
            >
              Dataset &amp; Code
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleExportReport}
              disabled={!evaluation}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Export Report
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1360px] mx-auto px-6 py-8 space-y-10">
        {/* Page Header & Experiment Controls */}
        <section id="overview" className="space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
            <div className="space-y-2 max-w-2xl">
              <div className="text-xs text-slate-500 flex flex-wrap items-center gap-2">
                <span>UCI Bank Marketing Dataset</span>
                <span aria-hidden="true">·</span>
                <span className="tabular-nums">n = 4,521 records</span>
                <span aria-hidden="true">·</span>
                <span className="tabular-nums">11.52% minority positive class (7.68:1 imbalance)</span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                Imbalanced Classification Model Card Dashboard
              </h1>
              <p className="text-sm text-slate-600 leading-relaxed">
                Live comparative evaluation of Weighted Gradient Boosting, Balanced Random Forest, and Weighted Logistic Regression trained on stratified 80/20 splits of real retail banking outreach records.
              </p>
            </div>

            <div className="text-xs text-slate-500 tabular-nums shrink-0">
              {isTraining
                ? 'Training classifiers on stratified split...'
                : evaluation
                  ? `Evaluated on ${evaluation.datasetSummary.testRows} holdout clients in ${evaluation.totalTrainTimeMs} ms`
                  : null}
            </div>
          </div>

          {/* Interactive Experiment Toolbar */}
          <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-5">
            <div className="flex flex-wrap items-center gap-6">
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-500">
                  Class Imbalance Mitigation
                </div>
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      { id: 'balanced_weights', label: 'Balanced Weights' },
                      { id: 'smote_oversampling', label: 'SMOTE Oversampling' },
                      { id: 'unweighted', label: 'Unweighted Baseline' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setStrategy(opt.id)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        strategy === opt.id
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-500">
                  Feature Scope (Leakage Control)
                </div>
                <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      { id: 'pre_call', label: 'Pre-Call Only (15 cols)' },
                      { id: 'all_features', label: 'Include Duration (16 cols)' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setFeatureScope(opt.id)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        featureScope === opt.id
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-4 min-w-[240px]">
              <div className="flex-1 space-y-1.5">
                <div className="flex items-center justify-between text-[11px] font-medium text-slate-600">
                  <label htmlFor="global-threshold">Decision Threshold (τ)</label>
                  <span className="font-mono text-slate-900 font-semibold tabular-nums">
                    {threshold.toFixed(2)}
                  </span>
                </div>
                <input
                  id="global-threshold"
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full accent-slate-900 cursor-pointer"
                />
              </div>
            </div>
          </div>

          {errorMessage && (
            <div className="border border-red-200 bg-red-50 text-red-800 rounded-lg p-4 text-sm">
              {errorMessage}
            </div>
          )}

          {/* 4-Column KPI Summary Strip */}
          {evaluation && summaryKpis ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1">
                <div className="text-xs text-slate-500">Minority Class Prevalence</div>
                <div className="font-mono text-2xl font-semibold text-slate-900 tabular-nums">
                  {(evaluation.datasetSummary.positiveRate * 100).toFixed(2)}%
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  {evaluation.datasetSummary.positiveCount} positive · {evaluation.datasetSummary.negativeCount.toLocaleString()} negative
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1">
                <div className="text-xs text-slate-500">Top ROC-AUC (Ranking)</div>
                <div className="font-mono text-2xl font-semibold text-emerald-700 tabular-nums">
                  {summaryKpis.topRoc.rocAuc.toFixed(3)}
                </div>
                <div className="text-xs text-slate-600 truncate">
                  {summaryKpis.topRoc.name} · PR-AUC {summaryKpis.topRoc.prAuc.toFixed(3)}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1">
                <div className="text-xs text-slate-500">Best F1-Score at τ = {threshold.toFixed(2)}</div>
                <div className="font-mono text-2xl font-semibold text-blue-700 tabular-nums">
                  {metricsByModel[summaryKpis.topF1.id].f1.toFixed(3)}
                </div>
                <div className="text-xs text-slate-600 truncate tabular-nums">
                  {summaryKpis.topF1.name} · Recall {(metricsByModel[summaryKpis.topF1.id].recall * 100).toFixed(1)}%
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1">
                <div className="text-xs text-slate-500">Peak Net Campaign Value</div>
                <div
                  className={`font-mono text-2xl font-semibold tabular-nums ${
                    summaryKpis.topNet >= 0 ? 'text-slate-900' : 'text-red-700'
                  }`}
                >
                  {summaryKpis.topNet < 0
                    ? `-$${Math.abs(summaryKpis.topNet).toLocaleString()}`
                    : `$${summaryKpis.topNet.toLocaleString()}`}
                </div>
                <div className="text-xs text-slate-600 truncate">
                  {summaryKpis.topValue.name} (${assumptions.contactCostUsd} call / ${assumptions.conversionValueUsd} LTV)
                </div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {[0, 1, 2, 3].map((k) => (
                <div
                  key={k}
                  className="bg-white border border-slate-200 rounded-lg p-4 h-[104px] animate-pulse"
                />
              ))}
            </div>
          )}
        </section>

        {evaluation && (
          <>
            {/* Confusion Matrices & ROC/PR Curves */}
            <section id="matrices-roc" className="space-y-6 pt-2">
              <div className="border-b border-slate-200 pb-3">
                <h2 className="text-xl font-bold text-slate-900">
                  Confusion Matrix Heatmaps &amp; Discrimination Curves
                </h2>
                <p className="text-xs text-slate-500 mt-1">
                  Compare true positive capture against false positive outreach across all three classifiers at τ = {threshold.toFixed(2)}.
                </p>
              </div>

              <ConfusionMatrixGrid
                models={evaluation.models}
                metricsByModel={metricsByModel}
                selectedModelId={selectedModelId}
                onSelectModel={setSelectedModelId}
                assumptions={assumptions}
              />

              <RocPrCharts
                models={evaluation.models}
                metricsByModel={metricsByModel}
                threshold={threshold}
                positivePrevalence={evaluation.datasetSummary.positiveRate}
              />
            </section>

            {/* Metrics Comparison Table & Threshold Trade-off */}
            <section id="metrics-table" className="space-y-6 pt-2">
              <MetricsComparisonTable
                models={evaluation.models}
                metricsByModel={metricsByModel}
                threshold={threshold}
                positiveRate={evaluation.datasetSummary.positiveRate}
                assumptions={assumptions}
                selectedModelId={selectedModelId}
                onSelectModel={setSelectedModelId}
              />

              <ThresholdTradeoffPanel
                models={evaluation.models}
                selectedModelId={selectedModelId}
                onSelectModel={setSelectedModelId}
                testLabels={evaluation.testLabels}
                threshold={threshold}
                onChangeThreshold={setThreshold}
                assumptions={assumptions}
                onChangeAssumptions={setAssumptions}
              />
            </section>

            {/* Model Cards & Stakeholder Analysis */}
            <section id="model-cards" className="space-y-6 pt-2">
              <div className="border-b border-slate-200 pb-3">
                <h2 className="text-xl font-bold text-slate-900">
                  Model Cards &amp; Selection Analysis
                </h2>
                <p className="text-xs text-slate-500 mt-1">
                  Architecture specifications, feature importance rankings, and deployment justification for business stakeholders.
                </p>
              </div>

              <ModelCardsAndAnalysis
                models={evaluation.models}
                metricsByModel={metricsByModel}
                threshold={threshold}
                strategy={strategy}
                assumptions={assumptions}
              />
            </section>

            {/* Dataset Rationale, Sample Inspector, & scikit-learn Code */}
            <section id="dataset-code" className="space-y-6 pt-2">
              <DatasetAndPipelineView
                summary={evaluation.datasetSummary}
                samplePredictions={evaluation.samplePredictions}
                models={evaluation.models}
                selectedModelId={selectedModelId}
                threshold={threshold}
                strategy={strategy}
                featureScope={featureScope}
              />
            </section>
          </>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1360px] mx-auto px-6 py-5 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>ModelCard Eval · Real-data evaluation on UCI Bank Marketing (Moro et al., 2011)</span>
          <span>Stratified 80/20 holdout evaluation · Metrics recomputed client-side</span>
        </div>
      </footer>
    </div>
  );
}
