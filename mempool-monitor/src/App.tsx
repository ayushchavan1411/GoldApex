import { useEffect, useMemo, useState } from "react";
import type { ChainSnapshot, MempoolSnapshot } from "./types";
import { WaveCanvas } from "./WaveCanvas";
import "./App.css";

const REFRESH_MS = 15_000;

function formatCount(n: number | null | undefined) {
  if (n == null) return "—";
  return n.toLocaleString();
}

function formatBytes(n: number | null | undefined) {
  if (n == null) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

function shortHash(hash: string) {
  if (hash.length < 16) return hash;
  return `${hash.slice(0, 10)}…${hash.slice(-8)}`;
}

function timeLabel(iso: string) {
  try {
    return new Date(iso).toLocaleTimeString("en-IN", {
      timeZone: "Asia/Calcutta",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default function App() {
  const [data, setData] = useState<MempoolSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [family, setFamily] = useState("all");
  const [selectedId, setSelectedId] = useState<string>("bitcoin");

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const load = async () => {
      try {
        const res = await fetch("/api/mempool");
        if (!res.ok) throw new Error(`API ${res.status}`);
        const json = (await res.json()) as MempoolSnapshot;
        if (cancelled) return;
        setData(json);
        setError(null);
        setSelectedId((prev) => {
          if (json.chains.some((c) => c.id === prev)) return prev;
          return json.chains[0]?.id ?? prev;
        });
      } catch (err) {
        if (!cancelled) setError(String((err as Error)?.message || err));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    load();
    timer = window.setInterval(load, REFRESH_MS);
    return () => {
      cancelled = true;
      if (timer) window.clearInterval(timer);
    };
  }, []);

  const families = useMemo(() => {
    const set = new Set((data?.chains || []).map((c) => c.family));
    return ["all", ...[...set].sort()];
  }, [data]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.chains || []).filter((c) => {
      if (family !== "all" && c.family !== family) return false;
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.symbol.toLowerCase().includes(q) ||
        c.id.toLowerCase().includes(q)
      );
    });
  }, [data, family, query]);

  const selected: ChainSnapshot | null = useMemo(() => {
    const inFilter = filtered.find((c) => c.id === selectedId);
    if (inFilter) return inFilter;
    return filtered[0] || null;
  }, [filtered, selectedId]);

  const histMax = Math.max(
    1,
    ...(selected?.feeHistogram?.map(([, v]) => v) || [1]),
  );

  return (
    <div className="app-shell">
      <header className="hero">
        <div className="hero-visual">
          <WaveCanvas pendingSum={data?.totals.pendingSum ?? 0} />
        </div>
        <div className="hero-copy">
          <p className="brand">
            PEND<span>.</span>
          </p>
          <h2>Mempool depth across every major chain.</h2>
          <p>
            Live pending queues, fee pressure, and congestion signals from Bitcoin
            to Solana — refreshed every few seconds.
          </p>
          <div className="hero-actions">
            <a className="btn btn-primary" href="#monitor">
              Watch live
            </a>
            <button
              className="btn btn-ghost"
              type="button"
              onClick={() => {
                document.getElementById("monitor")?.scrollIntoView();
              }}
            >
              {loading
                ? "Syncing chains…"
                : `${data?.totals.chains ?? 0} networks online`}
            </button>
          </div>
          <div className="live-pill">
            <span className="pulse" aria-hidden="true" />
            <span className="mono">
              {data
                ? `Updated ${timeLabel(data.updatedAt)} IST${data.cached ? " · cached" : ""}`
                : "Connecting to public RPC feeds"}
            </span>
          </div>
        </div>
      </header>

      <section className="panel" id="monitor">
        <div className="toolbar">
          <div>
            <h3>Live monitor</h3>
            <p className="toolbar-sub">
              Aggregated from mempool.space, Blockchair, PublicNode, XRPL, Aptos,
              and more.
            </p>
          </div>
          <div className="controls">
            <input
              className="field"
              placeholder="Search chain"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search chain"
            />
            <select
              className="field"
              value={family}
              onChange={(e) => setFamily(e.target.value)}
              aria-label="Filter family"
            >
              {families.map((f) => (
                <option key={f} value={f}>
                  {f === "all" ? "All families" : f}
                </option>
              ))}
            </select>
          </div>
        </div>

        {error && (
          <div className="error-banner">
            Could not refresh feeds ({error}). Showing last good snapshot when
            available.
          </div>
        )}

        <div className="stats-row">
          <div className="stat">
            <div className="label">Pending sum</div>
            <div className="value">{formatCount(data?.totals.pendingSum)}</div>
          </div>
          <div className="stat">
            <div className="label">Chains tracked</div>
            <div className="value">{formatCount(data?.totals.chains)}</div>
          </div>
          <div className="stat">
            <div className="label">Busy</div>
            <div className="value">{formatCount(data?.totals.busy)}</div>
          </div>
          <div className="stat">
            <div className="label">Congested</div>
            <div className="value">{formatCount(data?.totals.congested)}</div>
          </div>
        </div>

        <div className="layout">
          <div className="chain-list" role="list">
            {filtered.length === 0 && (
              <div className="empty">
                {loading ? "Loading mempools…" : "No chains match this filter."}
              </div>
            )}
            {filtered.map((chain, index) => (
              <button
                key={chain.id}
                type="button"
                role="listitem"
                className={`chain-row${selected?.id === chain.id ? " active" : ""}`}
                style={{ animationDelay: `${Math.min(index, 18) * 35}ms` }}
                onClick={() => setSelectedId(chain.id)}
              >
                <div className="chain-name">
                  <strong>
                    {chain.name}{" "}
                    <span className="mono" style={{ color: "var(--muted)" }}>
                      {chain.symbol}
                    </span>
                  </strong>
                  <span>
                    {chain.family} · via {chain.source}
                  </span>
                </div>
                <div className="metric pending">
                  <small>Pending</small>
                  {formatCount(chain.pending)}
                  {chain.queued != null && chain.queued > 0
                    ? ` +${formatCount(chain.queued)}q`
                    : ""}
                </div>
                <div className="metric fee">
                  <small>{chain.fee.label}</small>
                  {chain.fee.display}
                </div>
                <span className={`badge ${chain.congestion}`}>{chain.congestion}</span>
              </button>
            ))}
          </div>

          <aside className="detail" aria-live="polite">
            {selected ? (
              <>
                <h4>{selected.name}</h4>
                <p className="meta">
                  {selected.symbol} · {selected.family}
                  {selected.explorer ? (
                    <>
                      {" · "}
                      <a href={selected.explorer} target="_blank" rel="noreferrer">
                        Explorer
                      </a>
                    </>
                  ) : null}
                </p>
                <div className="detail-grid">
                  <div>
                    <small>Pending</small>
                    <strong>{formatCount(selected.pending)}</strong>
                  </div>
                  <div>
                    <small>Queued</small>
                    <strong>{formatCount(selected.queued)}</strong>
                  </div>
                  <div>
                    <small>Mempool size</small>
                    <strong>{formatBytes(selected.mempoolBytes)}</strong>
                  </div>
                  <div>
                    <small>TPS in queue</small>
                    <strong>
                      {selected.tps != null ? selected.tps.toFixed(2) : "—"}
                    </strong>
                  </div>
                  <div>
                    <small>Fee signal</small>
                    <strong>{selected.fee.display}</strong>
                  </div>
                  <div>
                    <small>Height / tip</small>
                    <strong>{formatCount(selected.height)}</strong>
                  </div>
                  <div>
                    <small>Price</small>
                    <strong>
                      {selected.priceUsd != null
                        ? `$${selected.priceUsd.toLocaleString()}`
                        : "—"}
                    </strong>
                  </div>
                  <div>
                    <small>Congestion</small>
                    <strong className="mono">{selected.congestion}</strong>
                  </div>
                </div>

                {selected.feeHistogram && selected.feeHistogram.length > 0 && (
                  <>
                    <div className="histogram" title="Bitcoin fee histogram (sample)">
                      {selected.feeHistogram.slice(0, 24).map(([rate, vsize], i) => (
                        <span
                          key={`${rate}-${i}`}
                          style={{ height: `${Math.max(6, (vsize / histMax) * 100)}%` }}
                          title={`${rate.toFixed?.(2) ?? rate} sat/vB`}
                        />
                      ))}
                    </div>
                    <p className="note">Fee-rate histogram across the Bitcoin backlog.</p>
                  </>
                )}

                {selected.note && <p className="note">{selected.note}</p>}

                {selected.id === "bitcoin" && data?.bitcoinRecent && (
                  <div className="recent">
                    <h5>Recently entered mempool</h5>
                    {data.bitcoinRecent.slice(0, 8).map((tx) => (
                      <div className="recent-row" key={tx.txid}>
                        <a
                          href={`https://mempool.space/tx/${tx.txid}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {shortHash(tx.txid)}
                        </a>
                        <span className="mono">
                          {tx.fee} sats · {tx.vsize} vB
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {selected.projectedBlocks && selected.projectedBlocks.length > 0 && (
                  <div className="recent">
                    <h5>Projected next blocks</h5>
                    {selected.projectedBlocks.map((b, i) => (
                      <div className="recent-row" key={i}>
                        <span>Block +{i + 1}</span>
                        <span className="mono">
                          {b.nTx} tx · median {b.medianFee.toFixed(1)} sat/vB
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div className="empty">Select a chain to inspect backlog detail.</div>
            )}
          </aside>
        </div>
      </section>

      <footer className="footer">
        <span>
          PEND uses public endpoints only — no wallet keys, no private mempool
          feeds.
        </span>
        <span className="mono">
          sources{" "}
          {data
            ? Object.entries(data.sources)
                .filter(([, ok]) => ok)
                .map(([k]) => k)
                .join(" · ")
            : "…"}
        </span>
      </footer>
    </div>
  );
}
