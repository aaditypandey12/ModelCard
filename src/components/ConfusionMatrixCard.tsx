import { useState } from 'react';
import { BusinessAssumptions, ModelEvaluation, ThresholdMetrics } from '../ml/types';

interface ConfusionMatrixGridProps {
  models: ModelEvaluation[];
  metricsByModel: Record<ModelEvaluation['id'], ThresholdMetrics>;
  selectedModelId: ModelEvaluation['id'];
  onSelectModel: (id: ModelEvaluation['id']) => void;
  assumptions: BusinessAssumptions;
}

type CellKey = 'tn' | 'fp' | 'fn' | 'tp';

export function ConfusionMatrixGrid({
  models,
  metricsByModel,
  selectedModelId,
  onSelectModel,
  assumptions,
}: ConfusionMatrixGridProps) {
  const [hoveredCell, setHoveredCell] = useState<{
    modelId: ModelEvaluation['id'];
    cell: CellKey;
  } | null>(null);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {models.map((model) => {
          const m = metricsByModel[model.id];
          const totalNeg = m.tn + m.fp || 1;
          const totalPos = m.fn + m.tp || 1;
          const totalAll = totalNeg + totalPos;
          const isSelected = model.id === selectedModelId;

          const cells: {
            key: CellKey;
            code: string;
            label: string;
            count: number;
            rowPct: number;
            totalPct: number;
            isCorrect: boolean;
            impactNote: string;
          }[] = [
            {
              key: 'tn',
              code: 'TN',
              label: 'True Negative',
              count: m.tn,
              rowPct: m.tn / totalNeg,
              totalPct: m.tn / totalAll,
              isCorrect: true,
              impactNote: `Correctly skipped non-subscribers · Saved $${(m.tn * assumptions.contactCostUsd).toLocaleString()} outreach`,
            },
            {
              key: 'fp',
              code: 'FP',
              label: 'False Positive',
              count: m.fp,
              rowPct: m.fp / totalNeg,
              totalPct: m.fp / totalAll,
              isCorrect: false,
              impactNote: `Unnecessary contact · Cost $${(m.fp * assumptions.contactCostUsd).toLocaleString()}`,
            },
            {
              key: 'fn',
              code: 'FN',
              label: 'False Negative',
              count: m.fn,
              rowPct: m.fn / totalPos,
              totalPct: m.fn / totalAll,
              isCorrect: false,
              impactNote: `Missed subscribers · Opportunity loss $${(m.fn * (assumptions.conversionValueUsd - assumptions.contactCostUsd)).toLocaleString()}`,
            },
            {
              key: 'tp',
              code: 'TP',
              label: 'True Positive',
              count: m.tp,
              rowPct: m.tp / totalPos,
              totalPct: m.tp / totalAll,
              isCorrect: true,
              impactNote: `Captured subscribers · Net gain $${(m.tp * (assumptions.conversionValueUsd - assumptions.contactCostUsd)).toLocaleString()}`,
            },
          ];

          const activeHover =
            hoveredCell?.modelId === model.id
              ? cells.find((c) => c.key === hoveredCell.cell)
              : null;

          return (
            <div
              key={model.id}
              onClick={() => onSelectModel(model.id)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectModel(model.id);
                }
              }}
              className={`bg-white border rounded-lg p-5 transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900 ${
                isSelected ? 'border-slate-900' : 'border-slate-200 hover:border-slate-300'
              }`}
            >
              <div className="flex items-start justify-between gap-3 mb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <span
                      className="inline-block w-2.5 h-2.5 rounded-sm shrink-0"
                      style={{ backgroundColor: model.color }}
                      aria-hidden="true"
                    />
                    <h3 className="text-sm font-semibold text-slate-900">{model.name}</h3>
                  </div>
                  <p className="text-xs text-slate-500 mt-1 tabular-nums">
                    F1 {(m.f1 * 100).toFixed(1)}% · Recall {(m.recall * 100).toFixed(1)}% · Precision {(m.precision * 100).toFixed(1)}%
                  </p>
                </div>
                {isSelected && (
                  <span className="text-xs font-medium text-slate-900 shrink-0 whitespace-nowrap">
                    Focused
                  </span>
                )}
              </div>

              <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-center text-xs">
                <div />
                <div className="text-center font-medium text-slate-500 pb-1">Pred: No (0)</div>
                <div className="text-center font-medium text-slate-500 pb-1">Pred: Yes (1)</div>

                {/* Row 0: Actual Negative */}
                <div className="text-right font-medium text-slate-500 pr-2 leading-tight">
                  <div>Actual</div>
                  <div>No (0)</div>
                </div>
                {cells.slice(0, 2).map((cell) => {
                  const intensity = Math.min(0.88, Math.max(0.08, cell.rowPct));
                  const bg = cell.isCorrect
                    ? `rgba(15, 23, 42, ${intensity * 0.14 + 0.03})`
                    : `rgba(217, 119, 6, ${intensity * 0.24 + 0.04})`;
                  return (
                    <div
                      key={cell.key}
                      onMouseEnter={() => setHoveredCell({ modelId: model.id, cell: cell.key })}
                      onMouseLeave={() => setHoveredCell(null)}
                      className="rounded-md border border-slate-200 p-3 flex flex-col justify-between min-h-[82px] transition-colors"
                      style={{ backgroundColor: bg }}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono text-[11px] font-semibold text-slate-700">
                          {cell.code}
                        </span>
                        <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                          {(cell.rowPct * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="font-mono text-xl font-semibold text-slate-900 tabular-nums mt-1">
                        {cell.count}
                      </div>
                      <div className="text-[11px] text-slate-600 truncate">
                        {cell.label}
                      </div>
                    </div>
                  );
                })}

                {/* Row 1: Actual Positive */}
                <div className="text-right font-medium text-slate-500 pr-2 leading-tight">
                  <div>Actual</div>
                  <div>Yes (1)</div>
                </div>
                {cells.slice(2, 4).map((cell) => {
                  const intensity = Math.min(0.92, Math.max(0.1, cell.rowPct));
                  const bg = cell.isCorrect
                    ? `rgba(29, 78, 216, ${intensity * 0.2 + 0.06})`
                    : `rgba(220, 38, 38, ${intensity * 0.2 + 0.04})`;
                  return (
                    <div
                      key={cell.key}
                      onMouseEnter={() => setHoveredCell({ modelId: model.id, cell: cell.key })}
                      onMouseLeave={() => setHoveredCell(null)}
                      className="rounded-md border border-slate-200 p-3 flex flex-col justify-between min-h-[82px] transition-colors"
                      style={{ backgroundColor: bg }}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono text-[11px] font-semibold text-slate-700">
                          {cell.code}
                        </span>
                        <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                          {(cell.rowPct * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="font-mono text-xl font-semibold text-slate-900 tabular-nums mt-1">
                        {cell.count}
                      </div>
                      <div className="text-[11px] text-slate-600 truncate">
                        {cell.label}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="mt-3 pt-3 border-t border-slate-100 min-h-[34px] flex items-center text-xs text-slate-600 tabular-nums">
                {activeHover ? (
                  <span>
                    <strong className="font-semibold text-slate-900">{activeHover.code}:</strong>{' '}
                    {activeHover.impactNote}
                  </span>
                ) : (
                  <span className="text-slate-500">
                    Hover any matrix cell to inspect row rate &amp; cost impact
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
