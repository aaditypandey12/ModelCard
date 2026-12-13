import { useState } from 'react';
import { CurvePoint, ModelEvaluation, ThresholdMetrics } from '../ml/types';

interface RocPrChartsProps {
  models: ModelEvaluation[];
  metricsByModel: Record<ModelEvaluation['id'], ThresholdMetrics>;
  threshold: number;
  positivePrevalence: number;
}

function buildPolylinePath(points: CurvePoint[], width: number, height: number, pad: number): string {
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  return points
    .map((pt, i) => {
      const x = pad + pt.x * innerW;
      const y = pad + (1 - pt.y) * innerH;
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(' ');
}

function buildAreaPath(points: CurvePoint[], width: number, height: number, pad: number): string {
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  const line = buildPolylinePath(points, width, height, pad);
  const lastX = pad + (points[points.length - 1]?.x ?? 1) * innerW;
  const firstX = pad + (points[0]?.x ?? 0) * innerW;
  const baseY = pad + innerH;
  return `${line} L ${lastX.toFixed(2)} ${baseY.toFixed(2)} L ${firstX.toFixed(2)} ${baseY.toFixed(2)} Z`;
}

export function RocPrCharts({
  models,
  metricsByModel,
  threshold,
  positivePrevalence,
}: RocPrChartsProps) {
  const [visibleModels, setVisibleModels] = useState<Record<ModelEvaluation['id'], boolean>>({
    gradient_boosting: true,
    random_forest: true,
    logistic_regression: true,
  });
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [activeChart, setActiveChart] = useState<'both' | 'roc' | 'pr'>('both');

  const toggleModel = (id: ModelEvaluation['id']) => {
    setVisibleModels((prev) => {
      const activeCount = Object.values(prev).filter(Boolean).length;
      if (prev[id] && activeCount === 1) return prev;
      return { ...prev, [id]: !prev[id] };
    });
  };

  const W = 520;
  const H = 370;
  const PAD = 48;
  const innerW = W - PAD * 2;
  const innerH = H - PAD * 2;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const findNearestPoint = (curve: CurvePoint[], targetX: number): CurvePoint => {
    let best = curve[0];
    let bestDist = Infinity;
    for (const pt of curve) {
      const d = Math.abs(pt.x - targetX);
      if (d < bestDist) {
        bestDist = d;
        best = pt;
      }
    }
    return best;
  };

  const renderChart = (mode: 'roc' | 'pr') => {
    const isRoc = mode === 'roc';
    const xLabel = isRoc ? 'False Positive Rate (1 − Specificity)' : 'Recall (Sensitivity / TPR)';
    const yLabel = isRoc ? 'True Positive Rate (Recall)' : 'Precision (PPV)';

    return (
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              {isRoc ? 'ROC Curve (Receiver Operating Characteristic)' : 'Precision–Recall Curve'}
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              {isRoc
                ? 'Circles mark each model’s live operating point at threshold τ'
                : `Baseline precision = ${(positivePrevalence * 100).toFixed(1)}% class prevalence`}
            </p>
          </div>
          <div className="text-xs font-mono text-slate-600 tabular-nums">
            τ = {threshold.toFixed(2)}
          </div>
        </div>

        <div className="relative">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto select-none"
            role="img"
            aria-label={isRoc ? 'ROC Curve comparing trained classifiers' : 'Precision-Recall Curve comparing trained classifiers'}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * W;
              const normX = (relX - PAD) / innerW;
              if (normX >= 0 && normX <= 1) setHoverX(normX);
              else setHoverX(null);
            }}
            onMouseLeave={() => setHoverX(null)}
          >
            {/* Grid lines */}
            {ticks.map((t) => {
              const gx = PAD + t * innerW;
              const gy = PAD + (1 - t) * innerH;
              return (
                <g key={t}>
                  <line x1={gx} y1={PAD} x2={gx} y2={PAD + innerH} stroke="#E2E8F0" strokeWidth={1} />
                  <line x1={PAD} y1={gy} x2={PAD + innerW} y2={gy} stroke="#E2E8F0" strokeWidth={1} />
                  <text
                    x={gx}
                    y={PAD + innerH + 18}
                    textAnchor="middle"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    {t.toFixed(1)}
                  </text>
                  <text
                    x={PAD - 10}
                    y={gy + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    {t.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* Axes border */}
            <rect
              x={PAD}
              y={PAD}
              width={innerW}
              height={innerH}
              fill="none"
              stroke="#CBD5E1"
              strokeWidth={1}
            />

            {/* Baseline */}
            {isRoc ? (
              <line
                x1={PAD}
                y1={PAD + innerH}
                x2={PAD + innerW}
                y2={PAD}
                stroke="#94A3B8"
                strokeDasharray="5 5"
                strokeWidth={1.25}
              />
            ) : (
              <line
                x1={PAD}
                y1={PAD + (1 - positivePrevalence) * innerH}
                x2={PAD + innerW}
                y2={PAD + (1 - positivePrevalence) * innerH}
                stroke="#94A3B8"
                strokeDasharray="5 5"
                strokeWidth={1.25}
              />
            )}

            {/* Subtle area fill for top visible model */}
            {models.map((m, idx) => {
              if (!visibleModels[m.id] || idx !== 0) return null;
              const pts = isRoc ? m.rocCurve : m.prCurve;
              return (
                <path
                  key={`${m.id}-area`}
                  d={buildAreaPath(pts, W, H, PAD)}
                  fill={m.color}
                  fillOpacity={0.07}
                />
              );
            })}

            {/* Model Curves */}
            {models.map((m) => {
              if (!visibleModels[m.id]) return null;
              const pts = isRoc ? m.rocCurve : m.prCurve;
              return (
                <path
                  key={m.id}
                  d={buildPolylinePath(pts, W, H, PAD)}
                  fill="none"
                  stroke={m.color}
                  strokeWidth={2.25}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              );
            })}

            {/* Live threshold operating points */}
            {models.map((m) => {
              if (!visibleModels[m.id]) return null;
              const tm = metricsByModel[m.id];
              const ox = isRoc ? tm.fpr : tm.recall;
              const oy = isRoc ? tm.recall : tm.precision;
              const cx = PAD + ox * innerW;
              const cy = PAD + (1 - oy) * innerH;
              return (
                <g key={`${m.id}-op`}>
                  <circle cx={cx} cy={cy} r={5.5} fill="#FFFFFF" stroke={m.color} strokeWidth={2.5} />
                </g>
              );
            })}

            {/* Hover vertical guide */}
            {hoverX !== null && (
              <line
                x1={PAD + hoverX * innerW}
                y1={PAD}
                x2={PAD + hoverX * innerW}
                y2={PAD + innerH}
                stroke="#64748B"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
            )}

            {/* Axis labels */}
            <text
              x={PAD + innerW / 2}
              y={H - 8}
              textAnchor="middle"
              className="fill-slate-600 text-[12px] font-medium"
            >
              {xLabel}
            </text>
            <text
              x={14}
              y={PAD + innerH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${PAD + innerH / 2})`}
              className="fill-slate-600 text-[12px] font-medium"
            >
              {yLabel}
            </text>
          </svg>
        </div>

        {/* Interactive Legend & Hover Readout */}
        <div className="mt-3 pt-3 border-t border-slate-100 space-y-2">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs">
            {models.map((m) => {
              const active = visibleModels[m.id];
              const tm = metricsByModel[m.id];
              const score = isRoc ? m.rocAuc : m.prAuc;
              const hoverPt =
                hoverX !== null ? findNearestPoint(isRoc ? m.rocCurve : m.prCurve, hoverX) : null;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => toggleModel(m.id)}
                  className={`flex items-center gap-2 py-0.5 text-left transition-opacity cursor-pointer ${
                    active ? 'opacity-100' : 'opacity-40'
                  }`}
                >
                  <span
                    className="inline-block w-3 h-0.5 rounded-full"
                    style={{ backgroundColor: m.color, height: '2.5px' }}
                    aria-hidden="true"
                  />
                  <span className="font-medium text-slate-800 whitespace-nowrap">{m.shortName}</span>
                  <span className="font-mono text-slate-600 tabular-nums whitespace-nowrap">
                    {isRoc ? 'AUC' : 'AP'} {score.toFixed(3)}
                  </span>
                  {hoverPt ? (
                    <span className="font-mono text-slate-500 tabular-nums whitespace-nowrap">
                      ({isRoc ? `TPR ${(hoverPt.y * 100).toFixed(0)}%` : `P ${(hoverPt.y * 100).toFixed(0)}%`})
                    </span>
                  ) : (
                    <span className="font-mono text-slate-500 tabular-nums whitespace-nowrap">
                      ({isRoc ? `TPR ${(tm.recall * 100).toFixed(0)}%` : `P ${(tm.precision * 100).toFixed(0)}%`})
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-4">
        <p className="text-xs text-slate-500">
          Click any model in the legend to isolate curves · Hover chart to trace threshold response
        </p>
        <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
          {(
            [
              { id: 'both', label: 'Side-by-Side' },
              { id: 'roc', label: 'ROC Only' },
              { id: 'pr', label: 'PR Only' },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setActiveChart(opt.id)}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeChart === opt.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div
        className={`grid gap-5 ${
          activeChart === 'both' ? 'grid-cols-1 xl:grid-cols-2' : 'grid-cols-1'
        }`}
      >
        {(activeChart === 'both' || activeChart === 'roc') && renderChart('roc')}
        {(activeChart === 'both' || activeChart === 'pr') && renderChart('pr')}
      </div>
    </div>
  );
}
