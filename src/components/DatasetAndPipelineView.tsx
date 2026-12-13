import { useMemo, useState } from 'react';
import { Check, Copy, Download, Search } from 'lucide-react';
import { generateSklearnReferenceCode } from '../ml/sklearnReference';
import {
  DatasetSummary,
  FeatureScope,
  ImbalanceStrategy,
  ModelEvaluation,
  SamplePredictionRow,
} from '../ml/types';

interface DatasetAndPipelineViewProps {
  summary: DatasetSummary;
  samplePredictions: SamplePredictionRow[];
  models: ModelEvaluation[];
  selectedModelId: ModelEvaluation['id'];
  threshold: number;
  strategy: ImbalanceStrategy;
  featureScope: FeatureScope;
}

type OutcomeFilter = 'all' | 'tp' | 'fp' | 'fn' | 'tn';

export function DatasetAndPipelineView({
  summary,
  samplePredictions,
  models,
  selectedModelId,
  threshold,
  strategy,
  featureScope,
}: DatasetAndPipelineViewProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [outcomeFilter, setOutcomeFilter] = useState<OutcomeFilter>('all');
  const [copied, setCopied] = useState(false);

  const focusedModel = models.find((m) => m.id === selectedModelId) ?? models[0];
  const sklearnCode = useMemo(
    () => generateSklearnReferenceCode(strategy, featureScope),
    [strategy, featureScope]
  );

  const classifyOutcome = (actual: 0 | 1, prob: number): Exclude<OutcomeFilter, 'all'> => {
    const pred = prob >= threshold ? 1 : 0;
    if (actual === 1 && pred === 1) return 'tp';
    if (actual === 0 && pred === 1) return 'fp';
    if (actual === 1 && pred === 0) return 'fn';
    return 'tn';
  };

  const filteredSamples = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return samplePredictions
      .filter((row) => {
        const outcome = classifyOutcome(row.actual, row.predictions[focusedModel.id]);
        if (outcomeFilter !== 'all' && outcome !== outcomeFilter) return false;
        if (!q) return true;
        return (
          row.record.job.toLowerCase().includes(q) ||
          row.record.education.toLowerCase().includes(q) ||
          row.record.poutcome.toLowerCase().includes(q) ||
          row.record.contact.toLowerCase().includes(q) ||
          row.record.month.toLowerCase().includes(q) ||
          String(row.record.age).includes(q)
        );
      })
      .slice(0, 25);
  }, [samplePredictions, searchQuery, outcomeFilter, focusedModel.id, threshold]);

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(sklearnCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownloadPy = () => {
    const blob = new Blob([sklearnCode], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'train_bank_marketing_models.py';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      {/* Dataset Rationale & Class Imbalance Breakdown */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-6">
        <div className="border-b border-slate-200 pb-4">
          <h3 className="text-lg font-semibold text-slate-900">
            Dataset Selection &amp; Class Imbalance Rationale
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {summary.source} · {summary.totalRows.toLocaleString()} client outreach records · Stratified 80/20 holdout split
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-[1.2fr_1fr] gap-6 items-start">
          <div className="space-y-3 text-sm text-slate-700 leading-relaxed">
            <p>
              We selected the <strong className="text-slate-900">UCI Bank Marketing dataset</strong> (Moro et al., 2011) representing real direct-marketing phone outreach campaigns by a Portuguese retail bank to predict term deposit subscription (<code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">y ∈ &#123;yes, no&#125;</code>). Out of <strong className="font-mono text-slate-900 tabular-nums">{summary.totalRows.toLocaleString()}</strong> records, only <strong className="font-mono text-slate-900 tabular-nums">{summary.positiveCount}</strong> (<strong className="font-mono text-slate-900 tabular-nums">{(summary.positiveRate * 100).toFixed(2)}%</strong>) subscribed, while <strong className="font-mono text-slate-900 tabular-nums">{summary.negativeCount.toLocaleString()}</strong> (<strong className="font-mono text-slate-900 tabular-nums">{((1 - summary.positiveRate) * 100).toFixed(2)}%</strong>) declined—creating a severe <strong className="font-mono text-slate-900 tabular-nums">{summary.imbalanceRatio.toFixed(2)} : 1</strong> class imbalance.
            </p>
            <p>
              This dataset mirrors real-world financial and fraud screening workflows: naive accuracy optimization collapses to predicting the majority class, yielding 88.5% accuracy yet zero business value. Additionally, we default to <strong className="text-slate-900">Pre-Call Features Only</strong> (excluding <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">duration</code>, which is only observed after a call concludes) so evaluation reflects genuine pre-outreach targeting capability.
            </p>
          </div>

          {/* Class Balance & Subgroup Conversion Rates */}
          <div className="space-y-4">
            <div className="border border-slate-200 rounded-lg p-4 space-y-2.5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                <span>Target Class Distribution (n = {summary.totalRows.toLocaleString()})</span>
                <span className="font-mono text-slate-500 tabular-nums">
                  {summary.imbalanceRatio.toFixed(1)}:1 Imbalance
                </span>
              </div>
              <div className="h-3 w-full bg-slate-200 rounded-full overflow-hidden flex">
                <div
                  className="bg-slate-400 h-full"
                  style={{ width: `${(1 - summary.positiveRate) * 100}%` }}
                  title={`No Subscription: ${summary.negativeCount}`}
                />
                <div
                  className="bg-blue-700 h-full"
                  style={{ width: `${summary.positiveRate * 100}%` }}
                  title={`Subscribed: ${summary.positiveCount}`}
                />
              </div>
              <div className="flex items-center justify-between text-xs text-slate-600 tabular-nums">
                <span>Negative (y = 0): {summary.negativeCount.toLocaleString()} ({((1 - summary.positiveRate) * 100).toFixed(1)}%)</span>
                <span className="font-semibold text-blue-800">
                  Positive (y = 1): {summary.positiveCount} ({(summary.positiveRate * 100).toFixed(1)}%)
                </span>
              </div>
            </div>

            <div className="border border-slate-200 rounded-lg p-4 space-y-2.5">
              <div className="text-xs font-semibold text-slate-800">
                Conversion Rate by Prior Campaign Outcome (poutcome)
              </div>
              <div className="space-y-2">
                {summary.categoricalRates[0]?.categories.map((cat) => (
                  <div key={cat.name} className="grid grid-cols-[90px_1fr_85px] items-center gap-3 text-xs">
                    <span className="font-mono text-[11px] text-slate-700 capitalize">{cat.name}</span>
                    <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-slate-800 rounded-full"
                        style={{ width: `${Math.min(100, cat.positiveRate * 100)}%` }}
                      />
                    </div>
                    <span className="text-right font-mono text-[11px] text-slate-600 tabular-nums">
                      {(cat.positiveRate * 100).toFixed(1)}% ({cat.count})
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Holdout Test-Set Prediction Inspector */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Holdout Test-Set Prediction Inspector ({focusedModel.name})
            </h3>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              Inspecting real test records classified at threshold τ = {threshold.toFixed(2)} (showing up to 25 matching rows)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter job, contact, month..."
                className="pl-8 pr-3 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-900 placeholder:text-slate-400 w-52"
              />
            </div>

            <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'all', label: 'All' },
                  { id: 'tp', label: 'TP' },
                  { id: 'fp', label: 'FP' },
                  { id: 'fn', label: 'FN' },
                  { id: 'tn', label: 'TN' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setOutcomeFilter(tab.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    outcomeFilter === tab.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                <th className="py-2.5 px-4 text-left">Record</th>
                <th className="py-2.5 px-3 text-left">Job / Education</th>
                <th className="py-2.5 px-3 text-right">Age</th>
                <th className="py-2.5 px-3 text-right">Balance (€)</th>
                <th className="py-2.5 px-3 text-left">Prior Outcome</th>
                <th className="py-2.5 px-3 text-right">GB Prob</th>
                <th className="py-2.5 px-3 text-right">RF Prob</th>
                <th className="py-2.5 px-3 text-right">LR Prob</th>
                <th className="py-2.5 px-3 text-center">Actual</th>
                <th className="py-2.5 px-4 text-right">Outcome ({focusedModel.shortName})</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {filteredSamples.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-8 text-center text-slate-500">
                    No test records match your current search or confusion-matrix cell filter.
                  </td>
                </tr>
              ) : (
                filteredSamples.map((row) => {
                  const outcome = classifyOutcome(row.actual, row.predictions[focusedModel.id]);
                  const outcomeText =
                    outcome === 'tp'
                      ? 'TP · Hit'
                      : outcome === 'fp'
                        ? 'FP · False Alarm'
                        : outcome === 'fn'
                          ? 'FN · Missed'
                          : 'TN · Skipped';
                  const outcomeColor =
                    outcome === 'tp'
                      ? 'text-blue-700 font-semibold'
                      : outcome === 'fp'
                        ? 'text-amber-700 font-medium'
                        : outcome === 'fn'
                          ? 'text-red-700 font-medium'
                          : 'text-slate-500';
                  return (
                    <tr key={row.record.id} className="h-10 hover:bg-slate-50">
                      <td className="py-2 px-4 font-mono text-slate-500 tabular-nums">
                        #{row.record.id}
                      </td>
                      <td className="py-2 px-3 text-slate-800 whitespace-nowrap">
                        {row.record.job} · {row.record.education}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                        {row.record.age}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                        {row.record.balance.toLocaleString()}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-600">
                        {row.record.poutcome} ({row.record.month})
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-800">
                        {(row.predictions.gradient_boosting * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-800">
                        {(row.predictions.random_forest * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-800">
                        {(row.predictions.logistic_regression * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-center font-mono tabular-nums">
                        {row.actual === 1 ? (
                          <span className="font-semibold text-blue-700">Yes (1)</span>
                        ) : (
                          <span className="text-slate-500">No (0)</span>
                        )}
                      </td>
                      <td className={`py-2 px-4 text-right font-mono whitespace-nowrap ${outcomeColor}`}>
                        {outcomeText}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Reproducible scikit-learn Reference Script */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Reproducible scikit-learn Training Pipeline
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Synced to your current configuration ({strategy.replace('_', ' ')} · {featureScope === 'pre_call' ? 'pre-call features only' : 'all 16 features'})
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopyCode}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-300 rounded-md bg-white text-slate-700 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy Python'}
            </button>
            <button
              type="button"
              onClick={handleDownloadPy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-900 rounded-md bg-slate-900 text-white hover:bg-slate-800 cursor-pointer whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Download .py
            </button>
          </div>
        </div>
        <pre className="p-5 bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
          <code>{sklearnCode}</code>
        </pre>
      </section>
    </div>
  );
}
