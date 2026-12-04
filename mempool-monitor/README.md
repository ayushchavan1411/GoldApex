# PEND — multi-chain mempool monitor

Live backlog, fee pressure, and congestion across major L1s and L2s.

## Run locally

```bash
npm install
npm run dev
```

- Web: http://127.0.0.1:5173
- API: http://127.0.0.1:8787/api/mempool

## Production

```bash
npm run build
npm start
```

Listens on `process.env.PORT` (default `8787`).

## Data sources

Public endpoints only: mempool.space, Blockchair, PublicNode RPCs, Gas Fee Predictor, XRPL, Aptos, Cosmos, NEAR, TronGrid, Solana RPC.
