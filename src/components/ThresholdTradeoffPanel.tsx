import { useMemo } from 'react';
import { computeThresholdMetrics } from '../ml/metrics';
import { BusinessAssumptions, ModelEvaluation } from '../ml/types';

interface ThresholdTradeoffPanelProps {
  models: ModelEvaluation[];
  selectedModelId: ModelEvaluation['id'];
  onSelectModel: (id: ModelEvaluation['id']) => void;
  testLabels: (0 | 1)[];
  threshold: number;
  onChangeThreshold: (t: number) => void;
  assumptions: BusinessAssumptions;
  onChangeAssumptions: (a: BusinessAssumptions) => void;
}

export function ThresholdTradeoffPanel({
  models,
  selectedModelId,
  onSelectModel,
  testLabels,
  threshold,
  onChangeThreshold,
  assumptions,
  onChangeAssumptions,
}: ThresholdTradeoffPanelProps) {
  const activeModel = models.find((m) => m.id === selectedModelId) ?? models[0];

  const sweep = useMemo(() => {
    const pts: {
      t: number;
      precision: number;
      recall: number;
      f1: number;
      profit: number;
    }[] = [];
    for (let step = 5; step <= 95; step += 2) {
      const t = step / 100;
      const m = computeThresholdMetrics(testLabels, activeModel.probabilities, t);
      const profit =
        m.tp * assumptions.conversionValueUsd - (m.tp + m.fp) * assumptions.contactCostUsd;
      pts.push({ t, precision: m.precision, recall: m.recall, f1: m.f1, profit });
    }
    return pts;
  }, [activeModel, testLabels, assumptions]);

  const profitOptimal = useMemo(() => {
    let best = sweep[0];
    for (const p of sweep) {
      if (p.profit > best.profit) best = p;
    }
    return best;
  }, [sweep]);

  const currentPoint = useMemo(() => {
    const m = computeThresholdMetrics(testLabels, activeModel.probabilities, threshold);
    const profit =
      m.tp * assumptions.conversionValueUsd - (m.tp + m.fp) * assumptions.contactCostUsd;
    return { t: threshold, precision: m.precision, recall: m.recall, f1: m.f1, profit, m };
  }, [activeModel, testLabels, threshold, assumptions]);

  const W = 620;
  const H = 260;
  const PAD_L = 48;
  const PAD_R = 20;
  const PAD_T = 20;
  const PAD_B = 36;
  const innerW = W - PAD_L - PAD_R;
  const innerH = H - PAD_T - PAD_B;

  const xPos = (t: number) => PAD_L + ((t - 0.05) / 0.9) * innerW;
  const yPos = (val: number) => PAD_T + (1 - Math.max(0, Math.min(1, val))) * innerH;

  const buildMetricPath = (key: 'precision' | 'recall' | 'f1') =>
    sweep
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xPos(p.t).toFixed(1)} ${yPos(p[key]).toFixed(1)}`)
      .join(' ');

  // Profit sparkbar range
  const minProfit = Math.min(0, ...sweep.map((s) => s.profit));
  const maxProfit = Math.max(100, ...sweep.map((s) => s.profit));
  const profitRange = maxProfit - minProfit || 1;
  const profitY = (p: number) => PAD_T + (1 - (p - minProfit) / profitRange) * innerH;

  const profitPath = sweep
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xPos(p.t).toFixed(1)} ${profitY(p.profit).toFixed(1)}`)
    .join(' ');

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Decision Threshold &amp; Business Cost-Benefit Optimization
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Adjust probability cutoff τ and campaign unit economics to balance false positives (wasted call cost) against false negatives (missed term deposits).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
          {models.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onSelectModel(m.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                m.id === activeModel.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {m.shortName}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[1.6fr_1fr] gap-6 items-start">
        {/* Precision / Recall / F1 vs Threshold Chart */}
        <div>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto select-none"
            role="img"
            aria-label="Precision, Recall, F1-score, and Net Campaign Value across decision thresholds"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((v) => {
              const gy = yPos(v);
              return (
                <g key={v}>
                  <line x1={PAD_L} y1={gy} x2={PAD_L + innerW} y2={gy} stroke="#E2E8F0" strokeWidth={1} />
                  <text
                    x={PAD_L - 8}
                    y={gy + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {(v * 100).toFixed(0)}%
                  </text>
                </g>
              );
            })}

            {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => {
              const gx = xPos(t);
              return (
                <g key={t}>
                  <line x1={gx} y1={PAD_T} x2={gx} y2={PAD_T + innerH} stroke="#F1F5F9" strokeWidth={1} />
                  <text
                    x={gx}
                    y={PAD_T + innerH + 16}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t.toFixed(1)}
                  </text>
                </g>
              );
            })}

            <rect
              x={PAD_L}
              y={PAD_T}
              width={innerW}
              height={innerH}
              fill="none"
              stroke="#CBD5E1"
              strokeWidth={1}
            />

            {/* Net Profit Normalized Dashed Overlay */}
            <path
              d={profitPath}
              fill="none"
              stroke="#0F766E"
              strokeWidth={1.75}
              strokeDasharray="4 3"
            />
            <path d={buildMetricPath('precision')} fill="none" stroke="#1D4ED8" strokeWidth={2} />
            <path d={buildMetricPath('recall')} fill="none" stroke="#B45309" strokeWidth={2} />
            <path d={buildMetricPath('f1')} fill="none" stroke="#0F172A" strokeWidth={2.25} />

            {/* Current Threshold Vertical Line */}
            <line
              x1={xPos(Math.min(0.95, Math.max(0.05, threshold)))}
              y1={PAD_T}
              x2={xPos(Math.min(0.95, Math.max(0.05, threshold)))}
              y2={PAD_T + innerH}
              stroke="#DC2626"
              strokeWidth={1.5}
            />

            <text
              x={PAD_L + innerW / 2}
              y={H - 4}
              textAnchor="middle"
              className="fill-slate-600 text-[11px] font-medium"
            >
              Classification Threshold (τ)
            </text>
          </svg>

          <div className="flex flex-wrap items-center justify-between gap-4 mt-2 pt-2 border-t border-slate-100 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5 text-slate-700">
                <span className="w-3 h-0.5 bg-blue-700 inline-block" /> Precision
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-700">
                <span className="w-3 h-0.5 bg-amber-700 inline-block" /> Recall
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-700">
                <span className="w-3 h-0.5 bg-slate-900 inline-block" /> F1-Score
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-700">
                <span className="w-3 h-0.5 border-t-2 border-dashed border-teal-700 inline-block" /> Net Value Curve
              </span>
            </div>
            <span className="font-mono text-slate-600 tabular-nums">
              Peak Value at τ = {profitOptimal.t.toFixed(2)} (${profitOptimal.profit.toLocaleString()})
            </span>
          </div>
        </div>

        {/* Interactive Controls & Live Trade-Off Readout */}
        <div className="space-y-4">
          <div className="border border-slate-200 rounded-lg p-4 bg-slate-50/70 space-y-3">
            <div className="flex items-center justify-between">
              <label htmlFor="threshold-slider" className="text-xs font-semibold text-slate-800">
                Operating Threshold (τ)
              </label>
              <span className="font-mono text-sm font-semibold text-slate-900 tabular-nums">
                {threshold.toFixed(2)}
              </span>
            </div>
            <input
              id="threshold-slider"
              type="range"
              min={0.05}
              max={0.95}
              step={0.01}
              value={threshold}
              onChange={(e) => onChangeThreshold(Number(e.target.value))}
              className="w-full accent-slate-900 cursor-pointer"
            />
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onChangeThreshold(0.5)}
                className="px-2.5 py-1 text-xs font-medium border border-slate-300 bg-white rounded-md text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap"
              >
                Standard 0.50
              </button>
              <button
                type="button"
                onClick={() => onChangeThreshold(activeModel.optimalF1Threshold)}
                className="px-2.5 py-1 text-xs font-medium border border-slate-300 bg-white rounded-md text-slate-700 hover:bg-slate-100 cursor-pointer whitespace-nowrap"
              >
                Max F1 ({activeModel.optimalF1Threshold.toFixed(2)})
              </button>
              <button
                type="button"
                onClick={() => onChangeThreshold(profitOptimal.t)}
                className="px-2.5 py-1 text-xs font-medium border border-slate-900 bg-slate-900 rounded-md text-white hover:bg-slate-800 cursor-pointer whitespace-nowrap"
              >
                Cost-Optimal ({profitOptimal.t.toFixed(2)})
              </button>
            </div>
          </div>

          <div className="border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="text-xs font-semibold text-slate-800">
              Campaign Economics (Holdout Test Set)
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="cost-call" className="block text-[11px] text-slate-500 mb-1">
                  Outreach Cost / Call ($)
                </label>
                <input
                  id="cost-call"
                  type="number"
                  min={1}
                  max={200}
                  value={assumptions.contactCostUsd}
                  onChange={(e) =>
                    onChangeAssumptions({
                      ...assumptions,
                      contactCostUsd: Math.max(1, Number(e.target.value) || 1),
                    })
                  }
                  className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md bg-white text-slate-900 tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="ltv-deposit" className="block text-[11px] text-slate-500 mb-1">
                  Deposit Conversion Value ($)
                </label>
                <input
                  id="ltv-deposit"
                  type="number"
                  min={10}
                  max={5000}
                  value={assumptions.conversionValueUsd}
                  onChange={(e) =>
                    onChangeAssumptions({
                      ...assumptions,
                      conversionValueUsd: Math.max(10, Number(e.target.value) || 10),
                    })
                  }
                  className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md bg-white text-slate-900 tabular-nums"
                />
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100 grid grid-cols-2 gap-y-2 text-xs tabular-nums">
              <div className="text-slate-500">Calls Placed (TP + FP)</div>
              <div className="text-right font-mono font-medium text-slate-900">
                {currentPoint.m.tp + currentPoint.m.fp} / {testLabels.length}
              </div>
              <div className="text-slate-500">Captured Subscribers (TP)</div>
              <div className="text-right font-mono font-medium text-slate-900">
                {currentPoint.m.tp} ({(currentPoint.recall * 100).toFixed(1)}% recall)
              </div>
              <div className="text-slate-500">Wasted Call Spend (FP)</div>
              <div className="text-right font-mono font-medium text-amber-700">
                -${(currentPoint.m.fp * assumptions.contactCostUsd).toLocaleString()}
              </div>
              <div className="text-slate-800 font-semibold">Projected Net Value</div>
              <div
                className={`text-right font-mono font-semibold ${
                  currentPoint.profit >= 0 ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {currentPoint.profit < 0
                  ? `-$${Math.abs(currentPoint.profit).toLocaleString()}`
                  : `$${currentPoint.profit.toLocaleString()}`}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
