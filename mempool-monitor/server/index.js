import express from "express";
import cors from "cors";
import path from "path";
import { fileURLToPath } from "url";
import { fetchAllMempools } from "./aggregator.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = Number(process.env.PORT) || 8787;

app.use(cors());
app.use(express.json());

let cache = { at: 0, data: null, error: null };
const CACHE_MS = 12_000;

async function getSnapshot() {
  const now = Date.now();
  if (cache.data && now - cache.at < CACHE_MS) {
    return { ...cache.data, cached: true, cacheAgeMs: now - cache.at };
  }
  try {
    const data = await fetchAllMempools();
    cache = { at: now, data, error: null };
    return { ...data, cached: false, cacheAgeMs: 0 };
  } catch (err) {
    if (cache.data) {
      return {
        ...cache.data,
        cached: true,
        cacheAgeMs: now - cache.at,
        staleError: String(err?.message || err),
      };
    }
    throw err;
  }
}

app.get("/healthz", (_req, res) => {
  res.json({ ok: true });
});

app.get("/api/mempool", async (_req, res) => {
  try {
    const snapshot = await getSnapshot();
    res.set("Cache-Control", "public, max-age=5");
    res.json(snapshot);
  } catch (err) {
    res.status(502).json({
      error: "Failed to aggregate mempool data",
      detail: String(err?.message || err),
    });
  }
});

app.get("/api/chains/:id", async (req, res) => {
  try {
    const snapshot = await getSnapshot();
    const chain = snapshot.chains.find((c) => c.id === req.params.id);
    if (!chain) {
      res.status(404).json({ error: "Unknown chain" });
      return;
    }
    res.json({
      updatedAt: snapshot.updatedAt,
      chain,
      bitcoinRecent: snapshot.bitcoinRecent ?? null,
      bitcoinFees: snapshot.bitcoinFees ?? null,
    });
  } catch (err) {
    res.status(502).json({
      error: "Failed to load chain",
      detail: String(err?.message || err),
    });
  }
});

const dist = path.join(__dirname, "..", "dist");
app.use(express.static(dist));
app.get(/^(?!\/api\/).*/, (_req, res) => {
  res.sendFile(path.join(dist, "index.html"), (err) => {
    if (err) res.status(404).send("Build the frontend first (npm run build).");
  });
});

app.listen(PORT, () => {
  console.log(`PEND mempool monitor listening on :${PORT}`);
});
