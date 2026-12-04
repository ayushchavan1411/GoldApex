export type Congestion = "calm" | "steady" | "busy" | "congested" | "unknown";

export type ChainSnapshot = {
  id: string;
  name: string;
  symbol: string;
  family: string;
  explorer?: string;
  pending: number | null;
  queued: number | null;
  mempoolBytes: number | null;
  tps: number | null;
  fee: {
    label: string;
    value: number | null;
    unit: string;
    display: string;
    extras?: Record<string, unknown>;
  };
  height: number | null;
  priceUsd: number | null;
  congestion: Congestion;
  source: string;
  note?: string;
  errors?: string[];
  totalFeeSats?: number;
  feeHistogram?: [number, number][];
  projectedBlocks?: Array<{
    nTx: number;
    medianFee: number;
    totalFees: number;
    blockVSize: number;
  }>;
};

export type MempoolSnapshot = {
  updatedAt: string;
  cached?: boolean;
  cacheAgeMs?: number;
  staleError?: string;
  totals: {
    chains: number;
    withPending: number;
    pendingSum: number;
    congested: number;
    busy: number;
  };
  sources: Record<string, boolean>;
  chains: ChainSnapshot[];
  bitcoinRecent: Array<{
    txid: string;
    fee: number;
    vsize: number;
    value: number;
  }> | null;
  bitcoinFees: {
    fastestFee: number;
    halfHourFee: number;
    hourFee: number;
    economyFee: number;
    minimumFee: number;
  } | null;
};
