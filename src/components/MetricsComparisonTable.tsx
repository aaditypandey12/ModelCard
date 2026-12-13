import { useState } from 'react';
import { BusinessAssumptions, ModelEvaluation, ThresholdMetrics } from '../ml/types';

interface MetricsComparisonTableProps {
  models: ModelEvaluation[];
  metricsByModel: Record<ModelEvaluation['id'], ThresholdMetrics>;
  threshold: number;
  positiveRate: number;
  assumptions: BusinessAssumptions;
  selectedModelId: ModelEvaluation['id'];
  onSelectModel: (id: ModelEvaluation['id']) => void;
}

type SortKey = 'f1' | 'precision' | 'recall' | 'rocAuc' | 'prAuc' | 'netProfit';

export function MetricsComparisonTable({
  models,
  metricsByModel,
  threshold,
  positiveRate,
  assumptions,
  selectedModelId,
  onSelectModel,
}: MetricsComparisonTableProps) {
  const [sortBy, setSortBy] = useState<SortKey>('rocAuc');

  const computeNetProfit = (m: ThresholdMetrics): number => {
    const contacted = m.tp + m.fp;
    const revenue = m.tp * assumptions.conversionValueUsd;
    const cost = contacted * assumptions.contactCostUsd;
    return revenue - cost;
  };

  const rows = models.map((model) => {
    const m = metricsByModel[model.id];
    const netProfit = computeNetProfit(m);
    return { model, m, netProfit };
  });

  const sortedRows = [...rows].sort((a, b) => {
    switch (sortBy) {
      case 'f1':
        return b.m.f1 - a.m.f1;
      case 'precision':
        return b.m.precision - a.m.precision;
      case 'recall':
        return b.m.recall - a.m.recall;
      case 'rocAuc':
        return b.model.rocAuc - a.model.rocAuc;
      case 'prAuc':
        return b.model.prAuc - a.model.prAuc;
      case 'netProfit':
        return b.netProfit - a.netProfit;
    }
  });

  const maxVals = {
    precision: Math.max(...rows.map((r) => r.m.precision)),
    recall: Math.max(...rows.map((r) => r.m.recall)),
    f1: Math.max(...rows.map((r) => r.m.f1)),
    rocAuc: Math.max(...rows.map((r) => r.model.rocAuc)),
    prAuc: Math.max(...rows.map((r) => r.model.prAuc)),
    netProfit: Math.max(...rows.map((r) => r.netProfit)),
  };

  const dummyAccuracy = 1 - positiveRate;

  const headers: { key: SortKey | null; label: string; align: 'left' | 'right' }[] = [
    { key: null, label: 'Classifier', align: 'left' },
    { key: 'precision', label: 'Precision', align: 'right' },
    { key: 'recall', label: 'Recall', align: 'right' },
    { key: 'f1', label: 'F1-Score', align: 'right' },
    { key: 'rocAuc', label: 'ROC-AUC', align: 'right' },
    { key: 'prAuc', label: 'PR-AUC', align: 'right' },
    { key: null, label: 'Balanced Acc.', align: 'right' },
    { key: null, label: 'Raw Acc. (Ref.)', align: 'right' },
    { key: 'netProfit', label: 'Net Value ($)', align: 'right' },
  ];

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Classifier Performance Comparison Table
          </h3>
          <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
            Holdout test set (n = {rows[0] ? rows[0].m.tp + rows[0].m.fp + rows[0].m.fn + rows[0].m.tn : 0}) evaluated at decision threshold τ = {threshold.toFixed(2)} · Click column headers to sort
          </p>
        </div>
        <div className="text-xs text-slate-500 tabular-nums">
          Majority-Class Dummy Baseline Accuracy: <strong className="text-slate-800">{(dummyAccuracy * 100).toFixed(1)}%</strong> (Recall 0.0%)
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-sm border-collapse">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
              {headers.map((h) => (
                <th
                  key={h.label}
                  className={`py-2.5 px-4 whitespace-nowrap ${
                    h.align === 'right' ? 'text-right' : 'text-left'
                  }`}
                >
                  {h.key ? (
                    <button
                      type="button"
                      onClick={() => setSortBy(h.key!)}
                      className={`inline-flex items-center gap-1 cursor-pointer hover:text-slate-900 ${
                        sortBy === h.key ? 'text-slate-900 font-semibold underline underline-offset-4' : ''
                      }`}
                    >
                      {h.label}
                    </button>
                  ) : (
                    h.label
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            {sortedRows.map(({ model, m, netProfit }) => {
              const isSelected = model.id === selectedModelId;
              return (
                <tr
                  key={model.id}
                  onClick={() => onSelectModel(model.id)}
                  className={`h-11 transition-colors cursor-pointer ${
                    isSelected ? 'bg-slate-50' : 'hover:bg-slate-50/70'
                  }`}
                >
                  <td className="py-2.5 px-4 whitespace-nowrap">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="inline-block w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: model.color }}
                        aria-hidden="true"
                      />
                      <div>
                        <div className="font-medium text-slate-900">{model.name}</div>
                        <div className="text-xs text-slate-500">
                          {model.family} · Opt. F1 τ = {model.optimalF1Threshold.toFixed(2)}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      m.precision === maxVals.precision ? 'font-semibold text-slate-900' : 'text-slate-700'
                    }`}
                  >
                    {(m.precision * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      m.recall === maxVals.recall ? 'font-semibold text-slate-900' : 'text-slate-700'
                    }`}
                  >
                    {(m.recall * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      m.f1 === maxVals.f1 ? 'font-semibold text-blue-700' : 'text-slate-700'
                    }`}
                  >
                    {m.f1.toFixed(3)}
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      model.rocAuc === maxVals.rocAuc ? 'font-semibold text-emerald-700' : 'text-slate-700'
                    }`}
                  >
                    {model.rocAuc.toFixed(3)}
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      model.prAuc === maxVals.prAuc ? 'font-semibold text-slate-900' : 'text-slate-700'
                    }`}
                  >
                    {model.prAuc.toFixed(3)}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                    {(m.balancedAccuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-500 whitespace-nowrap">
                    {(m.accuracy * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${
                      netProfit === maxVals.netProfit
                        ? 'font-semibold text-emerald-700'
                        : netProfit < 0
                          ? 'text-red-700'
                          : 'text-slate-800'
                    }`}
                  >
                    {netProfit < 0 ? `-$${Math.abs(netProfit).toLocaleString()}` : `$${netProfit.toLocaleString()}`}
                  </td>
                </tr>
              );
            })}

            {/* Majority-Class Dummy Reference Row */}
            <tr className="bg-slate-50/50 text-slate-500 h-10">
              <td className="py-2 px-4 whitespace-nowrap">
                <div className="text-xs font-medium text-slate-600">
                  Naive Majority Baseline (Always Predict "No")
                </div>
              </td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">0.0%</td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">0.0%</td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">0.000</td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">0.500</td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">
                {positiveRate.toFixed(3)}
              </td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">50.0%</td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">
                {(dummyAccuracy * 100).toFixed(1)}%
              </td>
              <td className="py-2 px-4 text-right font-mono text-xs tabular-nums">$0</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
