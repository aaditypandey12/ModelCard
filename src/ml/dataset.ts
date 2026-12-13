import rawBankCsv from '../data/bank.csv?raw';
import { BankRecord, DatasetSummary, FeatureScope } from './types';

export interface EncodedDataset {
  records: BankRecord[];
  trainRecords: BankRecord[];
  testRecords: BankRecord[];
  xTrain: Float64Array[];
  yTrain: Uint8Array;
  xTest: Float64Array[];
  yTest: Uint8Array;
  featureNames: string[];
  summary: DatasetSummary;
}

const NUMERIC_BASE_FEATURES: (keyof BankRecord)[] = [
  'age',
  'balance',
  'day',
  'campaign',
  'pdays',
  'previous',
];

const CATEGORICAL_FEATURES: { key: keyof BankRecord; values: string[] }[] = [
  {
    key: 'job',
    values: [
      'admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management',
      'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown',
    ],
  },
  {
    key: 'marital',
    values: ['divorced', 'married', 'single'],
  },
  {
    key: 'education',
    values: ['primary', 'secondary', 'tertiary', 'unknown'],
  },
  {
    key: 'defaultCredit',
    values: ['yes'],
  },
  {
    key: 'housing',
    values: ['yes'],
  },
  {
    key: 'loan',
    values: ['yes'],
  },
  {
    key: 'contact',
    values: ['cellular', 'telephone', 'unknown'],
  },
  {
    key: 'month',
    values: ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'],
  },
  {
    key: 'poutcome',
    values: ['failure', 'other', 'success', 'unknown'],
  },
];

export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

export function parseBankDataset(): BankRecord[] {
  const lines = rawBankCsv.trim().split(/\r?\n/);
  const records: BankRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const cols = line.split(';').map((c) => c.replace(/^"|"$/g, ''));
    if (cols.length < 17) continue;
    records.push({
      id: i,
      age: Number(cols[0]),
      job: cols[1],
      marital: cols[2],
      education: cols[3],
      defaultCredit: cols[4] === 'yes' ? 'yes' : 'no',
      balance: Number(cols[5]),
      housing: cols[6] === 'yes' ? 'yes' : 'no',
      loan: cols[7] === 'yes' ? 'yes' : 'no',
      contact: cols[8],
      day: Number(cols[9]),
      month: cols[10],
      duration: Number(cols[11]),
      campaign: Number(cols[12]),
      pdays: Number(cols[13]),
      previous: Number(cols[14]),
      poutcome: cols[15],
      y: cols[16] === 'yes' ? 1 : 0,
    });
  }
  return records;
}

let cachedRecords: BankRecord[] | null = null;

export function getBankRecords(): BankRecord[] {
  if (!cachedRecords) {
    cachedRecords = parseBankDataset();
  }
  return cachedRecords;
}

export function prepareStratifiedDataset(featureScope: FeatureScope): EncodedDataset {
  const records = getBankRecords();
  const rng = createRng(42);

  const posRecords: BankRecord[] = [];
  const negRecords: BankRecord[] = [];
  for (const r of records) {
    if (r.y === 1) posRecords.push(r);
    else negRecords.push(r);
  }

  shuffleInPlace(posRecords, rng);
  shuffleInPlace(negRecords, rng);

  const posTrainCount = Math.floor(posRecords.length * 0.8);
  const negTrainCount = Math.floor(negRecords.length * 0.8);

  const trainRecords = shuffleInPlace(
    [...posRecords.slice(0, posTrainCount), ...negRecords.slice(0, negTrainCount)],
    rng
  );
  const testRecords = shuffleInPlace(
    [...posRecords.slice(posTrainCount), ...negRecords.slice(negTrainCount)],
    rng
  );

  const numericKeys: (keyof BankRecord)[] =
    featureScope === 'all_features'
      ? [...NUMERIC_BASE_FEATURES, 'duration']
      : [...NUMERIC_BASE_FEATURES];

  // Derived binary indicator for prior contact (pdays >= 0)
  const featureNames: string[] = [
    ...numericKeys.map((k) => String(k)),
    'was_previously_contacted',
  ];
  for (const cat of CATEGORICAL_FEATURES) {
    for (const val of cat.values) {
      featureNames.push(`${String(cat.key)}=${val}`);
    }
  }

  // Compute training mean & std for numeric features (zero leakage)
  const numCount = numericKeys.length;
  const means = new Float64Array(numCount);
  const stds = new Float64Array(numCount);

  for (let j = 0; j < numCount; j++) {
    const key = numericKeys[j];
    let s = 0;
    for (let i = 0; i < trainRecords.length; i++) {
      s += Number(trainRecords[i][key]);
    }
    means[j] = s / trainRecords.length;
  }

  for (let j = 0; j < numCount; j++) {
    const key = numericKeys[j];
    const m = means[j];
    let v = 0;
    for (let i = 0; i < trainRecords.length; i++) {
      const d = Number(trainRecords[i][key]) - m;
      v += d * d;
    }
    stds[j] = Math.sqrt(v / trainRecords.length) || 1;
  }

  const encodeRow = (rec: BankRecord): Float64Array => {
    const vec = new Float64Array(featureNames.length);
    let idx = 0;
    for (let j = 0; j < numCount; j++) {
      const key = numericKeys[j];
      vec[idx++] = (Number(rec[key]) - means[j]) / stds[j];
    }
    vec[idx++] = rec.pdays >= 0 ? 1 : 0;
    for (const cat of CATEGORICAL_FEATURES) {
      const raw = String(rec[cat.key]);
      for (const val of cat.values) {
        vec[idx++] = raw === val ? 1 : 0;
      }
    }
    return vec;
  };

  const xTrain = trainRecords.map(encodeRow);
  const yTrain = new Uint8Array(trainRecords.map((r) => r.y));
  const xTest = testRecords.map(encodeRow);
  const yTest = new Uint8Array(testRecords.map((r) => r.y));

  // Build summary statistics on full dataset
  const numericSummarySpecs: { feature: keyof BankRecord; label: string }[] = [
    { feature: 'age', label: 'Client Age (yrs)' },
    { feature: 'balance', label: 'Avg. Yearly Balance (€)' },
    { feature: 'campaign', label: 'Contacts in Campaign' },
    { feature: 'previous', label: 'Prior Contacts' },
    { feature: 'duration', label: 'Last Call Duration (s)' },
  ];

  const numericDistributions = numericSummarySpecs.map((spec) => {
    const negVals = negRecords.map((r) => Number(r[spec.feature]));
    const posVals = posRecords.map((r) => Number(r[spec.feature]));
    return {
      feature: String(spec.feature),
      label: spec.label,
      negMean: mean(negVals),
      posMean: mean(posVals),
      negMedian: median(negVals),
      posMedian: median(posVals),
    };
  });

  const buildCatRates = (key: keyof BankRecord, label: string) => {
    const counts = new Map<string, { total: number; pos: number }>();
    for (const r of records) {
      const val = String(r[key]);
      const entry = counts.get(val) ?? { total: 0, pos: 0 };
      entry.total += 1;
      entry.pos += r.y;
      counts.set(val, entry);
    }
    const categories = Array.from(counts.entries())
      .map(([name, c]) => ({
        name,
        count: c.total,
        positiveRate: c.pos / c.total,
      }))
      .sort((a, b) => b.positiveRate - a.positiveRate);
    return { feature: String(key), label, categories };
  };

  const summary: DatasetSummary = {
    name: 'UCI Bank Marketing (Term Deposit Subscription)',
    source: 'Moro, Laureano & Cortez (2011) · UCI Machine Learning Repository',
    totalRows: records.length,
    trainRows: trainRecords.length,
    testRows: testRecords.length,
    positiveCount: posRecords.length,
    negativeCount: negRecords.length,
    positiveRate: posRecords.length / records.length,
    imbalanceRatio: negRecords.length / posRecords.length,
    featureCountRaw: featureScope === 'all_features' ? 16 : 15,
    featureCountEncoded: featureNames.length,
    trainPositiveCount: posTrainCount,
    testPositiveCount: posRecords.length - posTrainCount,
    numericDistributions,
    categoricalRates: [
      buildCatRates('poutcome', 'Previous Campaign Outcome'),
      buildCatRates('contact', 'Contact Channel'),
      buildCatRates('housing', 'Has Housing Loan'),
      buildCatRates('job', 'Occupation Segment'),
    ],
  };

  return {
    records,
    trainRecords,
    testRecords,
    xTrain,
    yTrain,
    xTest,
    yTest,
    featureNames,
    summary,
  };
}
