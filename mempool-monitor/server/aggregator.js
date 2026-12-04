const EVM_CHAINS = [
  {
    id: "ethereum",
    name: "Ethereum",
    symbol: "ETH",
    family: "evm",
    rpc: "https://ethereum.publicnode.com",
    explorer: "https://etherscan.io",
  },
  {
    id: "bsc",
    name: "BNB Chain",
    symbol: "BNB",
    family: "evm",
    rpc: "https://bsc-rpc.publicnode.com",
    explorer: "https://bscscan.com",
  },
  {
    id: "polygon",
    name: "Polygon",
    symbol: "POL",
    family: "evm",
    rpc: "https://polygon-bor-rpc.publicnode.com",
    explorer: "https://polygonscan.com",
  },
  {
    id: "arbitrum",
    name: "Arbitrum One",
    symbol: "ETH",
    family: "evm",
    rpc: "https://arbitrum-one-rpc.publicnode.com",
    explorer: "https://arbiscan.io",
  },
  {
    id: "optimism",
    name: "Optimism",
    symbol: "ETH",
    family: "evm",
    rpc: "https://optimism-rpc.publicnode.com",
    explorer: "https://optimistic.etherscan.io",
  },
  {
    id: "base",
    name: "Base",
    symbol: "ETH",
    family: "evm",
    rpc: "https://base-rpc.publicnode.com",
    explorer: "https://basescan.org",
  },
  {
    id: "avalanche",
    name: "Avalanche C-Chain",
    symbol: "AVAX",
    family: "evm",
    rpc: "https://avalanche-c-chain-rpc.publicnode.com",
    explorer: "https://snowtrace.io",
  },
  {
    id: "gnosis",
    name: "Gnosis",
    symbol: "xDAI",
    family: "evm",
    rpc: "https://gnosis-rpc.publicnode.com",
    explorer: "https://gnosisscan.io",
  },
  {
    id: "scroll",
    name: "Scroll",
    symbol: "ETH",
    family: "evm",
    rpc: "https://scroll-rpc.publicnode.com",
    explorer: "https://scrollscan.com",
  },
  {
    id: "linea",
    name: "Linea",
    symbol: "ETH",
    family: "evm",
    rpc: "https://linea-rpc.publicnode.com",
    explorer: "https://lineascan.build",
  },
];

const BLOCKCHAIR_META = {
  bitcoin: { name: "Bitcoin", symbol: "BTC", family: "utxo", explorer: "https://mempool.space" },
  "bitcoin-cash": { name: "Bitcoin Cash", symbol: "BCH", family: "utxo", explorer: "https://blockchair.com/bitcoin-cash" },
  litecoin: { name: "Litecoin", symbol: "LTC", family: "utxo", explorer: "https://litecoinspace.org" },
  dogecoin: { name: "Dogecoin", symbol: "DOGE", family: "utxo", explorer: "https://blockchair.com/dogecoin" },
  dash: { name: "Dash", symbol: "DASH", family: "utxo", explorer: "https://blockchair.com/dash" },
  zcash: { name: "Zcash", symbol: "ZEC", family: "utxo", explorer: "https://blockchair.com/zcash" },
  ecash: { name: "eCash", symbol: "XEC", family: "utxo", explorer: "https://blockchair.com/ecash" },
  groestlcoin: { name: "Groestlcoin", symbol: "GRS", family: "utxo", explorer: "https://blockchair.com/groestlcoin" },
  monero: { name: "Monero", symbol: "XMR", family: "privacy", explorer: "https://blockchair.com/monero" },
  ethereum: { name: "Ethereum", symbol: "ETH", family: "evm", explorer: "https://etherscan.io" },
  ripple: { name: "XRP Ledger", symbol: "XRP", family: "ledger", explorer: "https://xrpscan.com" },
  cardano: { name: "Cardano", symbol: "ADA", family: "utxo", explorer: "https://cardanoscan.io" },
  stellar: { name: "Stellar", symbol: "XLM", family: "ledger", explorer: "https://stellarchain.io" },
};

async function fetchJson(url, options = {}, timeoutMs = 10_000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: ctrl.signal });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function rpcCall(rpc, method, params = []) {
  const json = await fetchJson(
    rpc,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    },
    8_000,
  );
  if (json.error) throw new Error(json.error.message || "RPC error");
  return json.result;
}

function hexToNumber(hex) {
  if (hex == null) return null;
  try {
    return Number(BigInt(hex));
  } catch {
    return null;
  }
}

function weiToGwei(wei) {
  if (wei == null || Number.isNaN(wei)) return null;
  return wei / 1e9;
}

function congestionFromPending(pending) {
  if (pending == null) return "unknown";
  if (pending < 50) return "calm";
  if (pending < 500) return "steady";
  if (pending < 5000) return "busy";
  return "congested";
}

function congestionFromUtxo(count, sizeBytes) {
  if (count == null) return "unknown";
  if (count < 100 && (sizeBytes == null || sizeBytes < 1_000_000)) return "calm";
  if (count < 5_000) return "steady";
  if (count < 40_000) return "busy";
  return "congested";
}

async function settled(promise) {
  try {
    return { ok: true, value: await promise };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
}

async function fetchEvmChain(meta) {
  const [gasRes, poolRes, blockRes] = await Promise.all([
    settled(rpcCall(meta.rpc, "eth_gasPrice")),
    settled(rpcCall(meta.rpc, "txpool_status")),
    settled(rpcCall(meta.rpc, "eth_blockNumber")),
  ]);

  const gasWei = gasRes.ok ? hexToNumber(gasRes.value) : null;
  const pending = poolRes.ok ? hexToNumber(poolRes.value?.pending) : null;
  const queued = poolRes.ok ? hexToNumber(poolRes.value?.queued) : null;
  const height = blockRes.ok ? hexToNumber(blockRes.value) : null;

  const errors = [];
  if (!gasRes.ok) errors.push(`gas: ${gasRes.error}`);
  if (!poolRes.ok) errors.push(`txpool: ${poolRes.error}`);
  if (!blockRes.ok) errors.push(`block: ${blockRes.error}`);

  return {
    id: meta.id,
    name: meta.name,
    symbol: meta.symbol,
    family: meta.family,
    explorer: meta.explorer,
    pending,
    queued,
    mempoolBytes: null,
    tps: null,
    fee: {
      label: "gas",
      value: weiToGwei(gasWei),
      unit: "gwei",
      display: gasWei != null ? `${formatNum(weiToGwei(gasWei), 3)} gwei` : "—",
    },
    height,
    priceUsd: null,
    congestion: congestionFromPending(pending),
    source: "publicnode-rpc",
    errors: errors.length ? errors : undefined,
  };
}

function formatNum(n, digits = 2) {
  if (n == null || Number.isNaN(n)) return "—";
  if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (Math.abs(n) > 0 && Math.abs(n) < 0.001) {
    return Number(n).toExponential(2);
  }
  return Number(n).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function fromBlockchair(id, payload) {
  const meta = BLOCKCHAIR_META[id];
  if (!meta) return null;
  const d = payload?.data || payload || {};
  const pending = d.mempool_transactions ?? null;
  const mempoolBytes = d.mempool_size ?? null;
  const tps = d.mempool_tps ?? null;
  const height = d.best_block_height ?? null;
  const priceUsd = d.market_price_usd ?? null;

  let fee = { label: "fee", value: null, unit: "", display: "—" };
  if (d.suggested_transaction_fee_per_byte_sat != null) {
    fee = {
      label: "fee rate",
      value: d.suggested_transaction_fee_per_byte_sat,
      unit: "sat/vB",
      display: `${d.suggested_transaction_fee_per_byte_sat} sat/vB`,
    };
  } else if (d.mempool_median_gas_price != null) {
    const gwei = d.mempool_median_gas_price / 1e9;
    fee = {
      label: "median gas",
      value: gwei,
      unit: "gwei",
      display: `${formatNum(gwei, 3)} gwei`,
    };
  }

  return {
    id,
    name: meta.name,
    symbol: meta.symbol,
    family: meta.family,
    explorer: meta.explorer,
    pending,
    queued: null,
    mempoolBytes,
    tps,
    fee,
    height,
    priceUsd,
    congestion:
      meta.family === "evm"
        ? congestionFromPending(pending)
        : congestionFromUtxo(pending, mempoolBytes),
    source: "blockchair",
  };
}

async function fetchBitcoinDeep() {
  const [mempool, fees, recent, hist] = await Promise.all([
    settled(fetchJson("https://mempool.space/api/mempool")),
    settled(fetchJson("https://mempool.space/api/v1/fees/recommended")),
    settled(fetchJson("https://mempool.space/api/mempool/recent")),
    settled(fetchJson("https://mempool.space/api/v1/fees/mempool-blocks")),
  ]);

  return {
    mempool: mempool.ok ? mempool.value : null,
    fees: fees.ok ? fees.value : null,
    recent: recent.ok ? recent.value : null,
    projectedBlocks: hist.ok ? hist.value : null,
    errors: [mempool, fees, recent, hist]
      .filter((r) => !r.ok)
      .map((r) => r.error),
  };
}

async function fetchLitecoinDeep() {
  const res = await settled(fetchJson("https://litecoinspace.org/api/mempool"));
  return res.ok ? res.value : null;
}

async function fetchSolana() {
  const [feesRes, slotRes, perfRes] = await Promise.all([
    settled(
      rpcCall("https://solana-rpc.publicnode.com", "getRecentPrioritizationFees", []),
    ),
    settled(rpcCall("https://solana-rpc.publicnode.com", "getSlot", [])),
    settled(
      rpcCall("https://solana-rpc.publicnode.com", "getRecentPerformanceSamples", [1]),
    ),
  ]);

  const fees = feesRes.ok ? feesRes.value || [] : [];
  const values = fees.map((f) => f.prioritizationFee).filter((n) => typeof n === "number");
  values.sort((a, b) => a - b);
  const p50 = values.length ? values[Math.floor(values.length * 0.5)] : 0;
  const p90 = values.length ? values[Math.floor(values.length * 0.9)] : 0;
  const max = values.length ? values[values.length - 1] : 0;

  let tps = null;
  if (perfRes.ok && perfRes.value?.[0]) {
    const s = perfRes.value[0];
    tps = s.numTransactions / s.samplePeriodSecs;
  }

  return {
    id: "solana",
    name: "Solana",
    symbol: "SOL",
    family: "svm",
    explorer: "https://solscan.io",
    pending: null,
    queued: null,
    mempoolBytes: null,
    tps,
    fee: {
      label: "priority fee",
      value: p50,
      unit: "µLamports",
      display: `p50 ${p50} · p90 ${p90} · max ${max}`,
      extras: { p50, p90, max },
    },
    height: slotRes.ok ? slotRes.value : null,
    priceUsd: null,
    congestion: max > 50_000 ? "busy" : max > 5_000 ? "steady" : "calm",
    source: "publicnode-rpc",
    note: "Solana has no classic mempool; priority fees indicate scheduler pressure.",
  };
}

async function fetchXrpl() {
  const res = await settled(
    fetchJson("https://xrplcluster.com", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ method: "fee", params: [{}] }),
    }),
  );
  if (!res.ok) throw new Error(res.error);
  const r = res.value?.result || {};
  const queue = Number(r.current_queue_size ?? 0);
  const drops = Number(r.drops?.median_fee ?? r.drops?.base_fee ?? 0);
  return {
    id: "ripple",
    name: "XRP Ledger",
    symbol: "XRP",
    family: "ledger",
    explorer: "https://xrpscan.com",
    pending: queue,
    queued: null,
    mempoolBytes: null,
    tps: null,
    fee: {
      label: "median fee",
      value: drops,
      unit: "drops",
      display: `${drops} drops`,
    },
    height: r.ledger_current_index ?? null,
    priceUsd: null,
    congestion: congestionFromPending(queue),
    source: "xrplcluster",
  };
}

async function fetchAptos() {
  const res = await settled(
    fetchJson("https://fullnode.mainnet.aptoslabs.com/v1/estimate_gas_price"),
  );
  if (!res.ok) throw new Error(res.error);
  const v = res.value;
  return {
    id: "aptos",
    name: "Aptos",
    symbol: "APT",
    family: "move",
    explorer: "https://explorer.aptoslabs.com",
    pending: null,
    queued: null,
    mempoolBytes: null,
    tps: null,
    fee: {
      label: "gas estimate",
      value: v.gas_estimate,
      unit: "octas",
      display: `${v.gas_estimate} (prio ${v.prioritized_gas_estimate})`,
      extras: v,
    },
    height: null,
    priceUsd: null,
    congestion: "steady",
    source: "aptoslabs",
  };
}

async function fetchCosmos() {
  const res = await settled(
    fetchJson("https://cosmos-rpc.publicnode.com/num_unconfirmed_txs"),
  );
  if (!res.ok) throw new Error(res.error);
  const pending = Number(res.value?.result?.n_txs ?? res.value?.n_txs ?? 0);
  const bytes = Number(res.value?.result?.total_bytes ?? res.value?.total_bytes ?? 0);
  return {
    id: "cosmos",
    name: "Cosmos Hub",
    symbol: "ATOM",
    family: "cosmos",
    explorer: "https://www.mintscan.io/cosmos",
    pending,
    queued: null,
    mempoolBytes: bytes,
    tps: null,
    fee: { label: "fee", value: null, unit: "", display: "—" },
    height: null,
    priceUsd: null,
    congestion: congestionFromPending(pending),
    source: "publicnode-rpc",
  };
}

async function fetchNear() {
  const res = await settled(
    fetchJson("https://rpc.mainnet.near.org", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "gas_price",
        params: [null],
      }),
    }),
  );
  if (!res.ok) throw new Error(res.error);
  const yocto = res.value?.result?.gas_price;
  const tgas = yocto != null ? Number(yocto) / 1e12 : null;
  return {
    id: "near",
    name: "NEAR",
    symbol: "NEAR",
    family: "near",
    explorer: "https://nearblocks.io",
    pending: null,
    queued: null,
    mempoolBytes: null,
    tps: null,
    fee: {
      label: "gas price",
      value: tgas,
      unit: "Tgas",
      display: tgas != null ? `${formatNum(tgas, 4)} Tgas` : "—",
    },
    height: null,
    priceUsd: null,
    congestion: "steady",
    source: "publicnode-rpc",
  };
}

async function fetchTron() {
  const res = await settled(
    fetchJson("https://api.trongrid.io/wallet/getnodeinfo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  );
  if (!res.ok) throw new Error(res.error);
  const block = String(res.value?.block || "");
  const match = block.match(/Num:(\d+)/);
  const height = match ? Number(match[1]) : null;
  return {
    id: "tron",
    name: "TRON",
    symbol: "TRX",
    family: "tron",
    explorer: "https://tronscan.org",
    pending: null,
    queued: null,
    mempoolBytes: null,
    tps: null,
    fee: {
      label: "resources",
      value: null,
      unit: "",
      display: "energy / bandwidth",
    },
    height,
    priceUsd: null,
    congestion: "steady",
    source: "trongrid",
    note: "TRON uses energy/bandwidth resources rather than a classic gas mempool.",
  };
}

async function fetchL2GasOverlay() {
  const res = await settled(fetchJson("https://api.gasfeepredictor.com/api/l2-gas"));
  if (!res.ok) return {};
  const map = {};
  for (const n of res.value?.networks || []) {
    map[n.id] = n;
  }
  const eth = await settled(fetchJson("https://api.gasfeepredictor.com/api/gas-predictions"));
  if (eth.ok) map.ethereum_gas = eth.value?.current;
  return map;
}

function mergeEvmWithOverlays(chain, blockchairEth, l2map) {
  const next = { ...chain };
  if (chain.id === "ethereum" && blockchairEth) {
    if (next.pending == null && blockchairEth.pending != null) {
      next.pending = blockchairEth.pending;
      next.tps = blockchairEth.tps;
      next.priceUsd = blockchairEth.priceUsd;
      next.height = next.height ?? blockchairEth.height;
    } else {
      next.tps = next.tps ?? blockchairEth.tps;
      next.priceUsd = blockchairEth.priceUsd ?? next.priceUsd;
    }
  }
  const overlayKey =
    chain.id === "arbitrum"
      ? "arbitrum"
      : chain.id === "optimism"
        ? "optimism"
        : chain.id === "base"
          ? "base"
          : chain.id === "polygon"
            ? "polygon"
            : null;
  if (overlayKey && l2map[overlayKey]) {
    const o = l2map[overlayKey];
    next.fee = {
      ...next.fee,
      extras: {
        ...(next.fee.extras || {}),
        walletUsd: o.estimatedWalletFeeUsd,
        l1DataUsd: o.estimatedL1DataFeeUsd,
        nativeUsd: o.nativeUsd,
      },
      display:
        next.fee.value != null
          ? `${formatNum(next.fee.value, 4)} gwei · ~$${formatNum(o.estimatedWalletFeeUsd, 5)}`
          : next.fee.display,
    };
    next.priceUsd = o.nativeUsd ?? next.priceUsd;
  }
  if (chain.id === "ethereum" && l2map.ethereum_gas) {
    const g = l2map.ethereum_gas;
    next.fee = {
      label: "gas",
      value: g.average,
      unit: "gwei",
      display: `${formatNum(g.low, 2)} / ${formatNum(g.average, 2)} / ${formatNum(g.high, 2)} gwei`,
      extras: { low: g.low, average: g.average, high: g.high, source: g.source },
    };
  }
  return next;
}

export async function fetchAllMempools() {
  const updatedAt = new Date().toISOString();

  const [
    blockchairRes,
    bitcoinDeepRes,
    litecoinDeepRes,
    evmResults,
    solanaRes,
    xrplRes,
    aptosRes,
    cosmosRes,
    nearRes,
    tronRes,
    l2Res,
  ] = await Promise.all([
    settled(fetchJson("https://api.blockchair.com/stats")),
    settled(fetchBitcoinDeep()),
    settled(fetchLitecoinDeep()),
    Promise.all(EVM_CHAINS.map((c) => settled(fetchEvmChain(c)))),
    settled(fetchSolana()),
    settled(fetchXrpl()),
    settled(fetchAptos()),
    settled(fetchCosmos()),
    settled(fetchNear()),
    settled(fetchTron()),
    settled(fetchL2GasOverlay()),
  ]);

  const sources = {
    blockchair: blockchairRes.ok,
    mempoolSpace: bitcoinDeepRes.ok,
    litecoinspace: litecoinDeepRes.ok,
    publicnode: true,
    gasfeepredictor: l2Res.ok,
    xrpl: xrplRes.ok,
    aptos: aptosRes.ok,
    cosmos: cosmosRes.ok,
    near: nearRes.ok,
    tron: tronRes.ok,
    solana: solanaRes.ok,
  };

  const byId = new Map();

  if (blockchairRes.ok) {
    const data = blockchairRes.value?.data || {};
    for (const [id, payload] of Object.entries(data)) {
      if (id === "cross-chain") continue;
      const chain = fromBlockchair(id, payload);
      if (chain) byId.set(id, chain);
    }
  }

  const l2map = l2Res.ok ? l2Res.value : {};
  const ethFromBc = byId.get("ethereum");

  for (const result of evmResults) {
    if (!result.ok) continue;
    const merged = mergeEvmWithOverlays(result.value, ethFromBc, l2map);
    // Prefer live RPC pending counts over Blockchair for EVM where available
    if (merged.id === "ethereum" && byId.has("ethereum")) {
      const prev = byId.get("ethereum");
      byId.set("ethereum", {
        ...prev,
        ...merged,
        priceUsd: merged.priceUsd ?? prev.priceUsd,
        tps: merged.tps ?? prev.tps,
      });
    } else {
      byId.set(merged.id, merged);
    }
  }

  if (bitcoinDeepRes.ok && bitcoinDeepRes.value?.mempool) {
    const deep = bitcoinDeepRes.value;
    const prev = byId.get("bitcoin") || {
      id: "bitcoin",
      name: "Bitcoin",
      symbol: "BTC",
      family: "utxo",
      explorer: "https://mempool.space",
    };
    const count = deep.mempool.count;
    byId.set("bitcoin", {
      ...prev,
      pending: count,
      mempoolBytes: deep.mempool.vsize,
      fee: deep.fees
        ? {
            label: "recommended",
            value: deep.fees.halfHourFee,
            unit: "sat/vB",
            display: `${deep.fees.fastestFee} / ${deep.fees.halfHourFee} / ${deep.fees.hourFee} sat/vB`,
            extras: deep.fees,
          }
        : prev.fee,
      congestion: congestionFromUtxo(count, deep.mempool.vsize),
      source: "mempool.space",
      totalFeeSats: deep.mempool.total_fee,
      feeHistogram: deep.mempool.fee_histogram?.slice?.(0, 24) ?? null,
      projectedBlocks: deep.projectedBlocks?.slice?.(0, 6) ?? null,
    });
  }

  if (litecoinDeepRes.ok && litecoinDeepRes.value) {
    const prev = byId.get("litecoin") || {
      id: "litecoin",
      name: "Litecoin",
      symbol: "LTC",
      family: "utxo",
      explorer: "https://litecoinspace.org",
    };
    byId.set("litecoin", {
      ...prev,
      pending: litecoinDeepRes.value.count,
      mempoolBytes: litecoinDeepRes.value.vsize,
      congestion: congestionFromUtxo(
        litecoinDeepRes.value.count,
        litecoinDeepRes.value.vsize,
      ),
      source: "litecoinspace",
    });
  }

  // Prefer live XRPL fee endpoint over Blockchair ripple stub
  if (xrplRes.ok) {
    const prev = byId.get("ripple");
    byId.set("ripple", {
      ...(prev || {}),
      ...xrplRes.value,
      priceUsd: prev?.priceUsd ?? xrplRes.value.priceUsd,
      tps: prev?.tps ?? xrplRes.value.tps,
    });
  }

  for (const result of [solanaRes, aptosRes, cosmosRes, nearRes, tronRes]) {
    if (result.ok) byId.set(result.value.id, result.value);
  }

  const chains = [...byId.values()].sort((a, b) => {
    const ap = a.pending ?? -1;
    const bp = b.pending ?? -1;
    if (ap !== bp) return bp - ap;
    return a.name.localeCompare(b.name);
  });

  const totals = {
    chains: chains.length,
    withPending: chains.filter((c) => c.pending != null).length,
    pendingSum: chains.reduce((sum, c) => sum + (c.pending || 0), 0),
    congested: chains.filter((c) => c.congestion === "congested").length,
    busy: chains.filter((c) => c.congestion === "busy").length,
  };

  return {
    updatedAt,
    totals,
    sources,
    chains,
    bitcoinRecent: bitcoinDeepRes.ok ? bitcoinDeepRes.value?.recent ?? null : null,
    bitcoinFees: bitcoinDeepRes.ok ? bitcoinDeepRes.value?.fees ?? null : null,
  };
}
