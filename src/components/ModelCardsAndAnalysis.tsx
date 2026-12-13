import { BusinessAssumptions, ImbalanceStrategy, ModelEvaluation, ThresholdMetrics } from '../ml/types';

interface ModelCardsAndAnalysisProps {
  models: ModelEvaluation[];
  metricsByModel: Record<ModelEvaluation['id'], ThresholdMetrics>;
  threshold: number;
  strategy: ImbalanceStrategy;
  assumptions: BusinessAssumptions;
}

export function ModelCardsAndAnalysis({
  models,
  metricsByModel,
  threshold,
  strategy,
  assumptions,
}: ModelCardsAndAnalysisProps) {
  // Identify statistical leaders dynamically from live run
  const byRoc = [...models].sort((a, b) => b.rocAuc - a.rocAuc);
  const byF1 = [...models].sort(
    (a, b) => metricsByModel[b.id].f1 - metricsByModel[a.id].f1
  );
  const byNetValue = [...models].sort((a, b) => {
    const ma = metricsByModel[a.id];
    const mb = metricsByModel[b.id];
    const va = ma.tp * assumptions.conversionValueUsd - (ma.tp + ma.fp) * assumptions.contactCostUsd;
    const vb = mb.tp * assumptions.conversionValueUsd - (mb.tp + mb.fp) * assumptions.contactCostUsd;
    return vb - va;
  });

  const topRocModel = byRoc[0];
  const topF1Model = byF1[0];
  const topValueModel = byNetValue[0];
  const linearModel = models.find((m) => m.id === 'logistic_regression') ?? models[models.length - 1];

  const topRocM = metricsByModel[topRocModel.id];
  const linearM = metricsByModel[linearModel.id];

  const formatMoney = (v: number) =>
    v < 0 ? `-$${Math.abs(v).toLocaleString()}` : `$${v.toLocaleString()}`;

  const topValueMetrics = metricsByModel[topValueModel.id];
  const topNetProfit =
    topValueMetrics.tp * assumptions.conversionValueUsd -
    (topValueMetrics.tp + topValueMetrics.fp) * assumptions.contactCostUsd;

  const linearNetProfit =
    linearM.tp * assumptions.conversionValueUsd -
    (linearM.tp + linearM.fp) * assumptions.contactCostUsd;

  return (
    <div className="space-y-8">
      {/* Model Cards Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {models.map((model) => {
          const m = metricsByModel[model.id];
          const maxImp = model.featureImportances[0]?.importance || 1;
          return (
            <article
              key={model.id}
              className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between space-y-5"
            >
              <div className="space-y-4">
                {/* Header */}
                <div className="border-b border-slate-100 pb-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className="inline-block w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: model.color }}
                        aria-hidden="true"
                      />
                      <h3 className="text-base font-semibold text-slate-900">{model.name}</h3>
                    </div>
                    <span className="font-mono text-xs text-slate-500 tabular-nums">
                      {model.trainingTimeMs} ms
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    {model.family} · {model.imbalanceHandlingNote}
                  </p>
                  <code className="block mt-2 text-[11px] font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5 overflow-x-auto whitespace-nowrap">
                    {model.sklearnEquivalent}
                  </code>
                </div>

                {/* Key Metrics Strip */}
                <div className="grid grid-cols-4 gap-2 text-center border-b border-slate-100 pb-4">
                  <div>
                    <div className="text-[11px] text-slate-500">ROC-AUC</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 tabular-nums mt-0.5">
                      {model.rocAuc.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">PR-AUC</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 tabular-nums mt-0.5">
                      {model.prAuc.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">F1 (τ={threshold.toFixed(2)})</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 tabular-nums mt-0.5">
                      {m.f1.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Brier</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 tabular-nums mt-0.5">
                      {model.brierScore.toFixed(3)}
                    </div>
                  </div>
                </div>

                {/* Top Feature Importances */}
                <div>
                  <h4 className="text-xs font-semibold text-slate-800 mb-2.5">
                    Top Predictive Drivers (Normalized)
                  </h4>
                  <div className="space-y-2">
                    {model.featureImportances.slice(0, 6).map((fi) => (
                      <div key={fi.feature} className="space-y-0.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-mono text-[11px] text-slate-700 truncate max-w-[200px]">
                            {fi.feature}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                            {fi.direction === 'positive'
                              ? '+ '
                              : fi.direction === 'negative'
                                ? '− '
                                : ''}
                            {(fi.importance * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${Math.max(4, (fi.importance / maxImp) * 100)}%`,
                              backgroundColor:
                                fi.direction === 'negative' ? '#94A3B8' : model.color,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Hyperparameters */}
                <div className="pt-2 border-t border-slate-100">
                  <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-xs">
                    {model.hyperparameters.map((hp) => (
                      <div key={hp.label} className="flex justify-between gap-2">
                        <span className="text-slate-500">{hp.label}</span>
                        <span className="font-mono text-[11px] text-slate-800 tabular-nums">
                          {hp.value}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Strengths & Limitations */}
              <div className="pt-3 border-t border-slate-200 space-y-2.5 text-xs">
                <div>
                  <div className="font-semibold text-slate-800 mb-1">Strengths</div>
                  <ul className="space-y-1 text-slate-600 list-disc list-inside">
                    {model.strengths.map((s) => (
                      <li key={s}>{s}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="font-semibold text-slate-800 mb-1">Trade-Offs &amp; Caveats</div>
                  <ul className="space-y-1 text-slate-600 list-disc list-inside">
                    {model.limitations.map((l) => (
                      <li key={l}>{l}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {/* Stakeholder Comparative Analysis & Recommendation */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-200 pb-4">
          <div>
            <h3 className="text-lg font-semibold text-slate-900">
              Model Selection &amp; Stakeholder Trade-Off Analysis
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Live analytical synthesis computed from the active {strategy.replace('_', ' ')} evaluation run at τ = {threshold.toFixed(2)}
            </p>
          </div>
          <span className="text-xs font-medium text-emerald-800 tabular-nums">
            Recommended Primary: {topRocModel.name}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-sm text-slate-700 leading-relaxed">
          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-slate-900">
              1. Why {topRocModel.name} Is Preferred for Deployment
            </h4>
            <p>
              Because only <strong className="text-slate-900">11.5%</strong> of clients subscribe to a term deposit, raw accuracy is a misleading benchmark—a trivial classifier predicting zero subscriptions achieves <strong className="font-mono text-slate-900 tabular-nums">88.5%</strong> accuracy while capturing zero revenue. Evaluating ranking quality via ROC-AUC and Precision–Recall AUC shows that <strong className="text-slate-900">{topRocModel.name}</strong> leads discrimination with <strong className="font-mono text-slate-900 tabular-nums">ROC-AUC = {topRocModel.rocAuc.toFixed(3)}</strong> and <strong className="font-mono text-slate-900 tabular-nums">PR-AUC = {topRocModel.prAuc.toFixed(3)}</strong>, compared to <strong className="font-mono text-slate-900 tabular-nums">{linearModel.rocAuc.toFixed(3)}</strong> / <strong className="font-mono text-slate-900 tabular-nums">{linearModel.prAuc.toFixed(3)}</strong> for {linearModel.name}.
            </p>
            <p>
              Tree-based ensembles capture non-linear interactions across <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">poutcome=success</code>, contact channel, seasonal timing (<code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">month</code>), and account balance without manual polynomial engineering. At τ = {threshold.toFixed(2)}, {topF1Model.name} achieves the strongest F1 balance (<strong className="font-mono text-slate-900 tabular-nums">{metricsByModel[topF1Model.id].f1.toFixed(3)}</strong>), while {topValueModel.name} generates <strong className="font-mono text-slate-900 tabular-nums">{formatMoney(topNetProfit)}</strong> in projected net campaign value versus <strong className="font-mono text-slate-900 tabular-nums">{formatMoney(linearNetProfit)}</strong> for {linearModel.shortName}.
            </p>
          </div>

          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-slate-900">
              2. False Positives vs. False Negatives &amp; Governance Trade-Offs
            </h4>
            <p>
              In outbound retail banking, errors are asymmetric: each <strong className="text-slate-900">False Positive</strong> costs <strong className="font-mono text-slate-900 tabular-nums">${assumptions.contactCostUsd}</strong> in agent outreach and risks minor customer fatigue, whereas each <strong className="text-slate-900">False Negative</strong> forfeits <strong className="font-mono text-slate-900 tabular-nums">${assumptions.conversionValueUsd}</strong> in net term-deposit lifetime value. Consequently, stakeholders should tune the operating threshold below 0.50 when capacity allows, prioritizing <strong className="text-slate-900">Recall</strong> ({(topRocM.recall * 100).toFixed(1)}% at current τ) while monitoring Precision ({(topRocM.precision * 100).toFixed(1)}%) to stay above the breakeven conversion rate ({((assumptions.contactCostUsd / assumptions.conversionValueUsd) * 100).toFixed(1)}%).
            </p>
            <p>
              <strong className="text-slate-900">When to prefer Weighted Logistic Regression:</strong> If model risk governance requires strict monotonic sign-level explainability or sub-millisecond scoring without tree traversal, {linearModel.name} remains a viable challenger—especially paired with calibrated threshold tuning. Note also that under <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">class_weight=&apos;balanced&apos;</code>, predicted probabilities reflect weighted priors and should undergo isotonic/Platt recalibration before being interpreted as true conversion probabilities.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
