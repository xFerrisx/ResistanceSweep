# Resistance Sweep & Candle Suppression (long/short)

Production-structured Python 3.11+ implementation of two **15-minute liquidity
sweep** strategies for Bybit USDT perpetual futures:

* a **short** resistance-sweep + upper-wick suppression strategy, and
* a mirror-image **long** support-sweep + lower-wick rejection strategy.

Both sides share the same closed-candle, fixed-risk, post-only execution engine
and run concurrently within one portfolio cap. The bot ships with:

* an async demo/live bot (`ccxt.async_support`),
* a deterministic portfolio backtester,
* a shared pure strategy engine used by both,
* persistent state with startup reconciliation,
* fixed-fractional sizing and layered kill-switches,
* structured JSON logs plus optional Telegram/Discord alerts,
* an automated funnel/trade reporter with Markdown, JSON, digest, and CLI output,
* a zero-dependency local web dashboard for live monitoring.

> This is trading software, not financial advice. Run it on Bybit Demo Trading
> first and independently verify order behavior, fees, liquidation logic, and
> symbol constraints before risking capital.

---

## 1. Strategy rules

### Higher-timeframe filter (1H)

* A new **short** is allowed only when the most recent **closed** 1H candle
  closes below its 1H `EMA(200)`.
* A new **long** is allowed only when that candle closes above the 1H
  `EMA(200)`.

The two regime filters are mutually exclusive, so one confirmation candle can
produce at most one side.

### Short: resistance (15m)

The latest confirmed Swing High is found with strict fractal logic:

```text
high[i] > max(high[i-3 : i])  and  high[i] > max(high[i+1 : i+4])
```

A pivot is only usable after the three right-hand candles have closed. The most
recent confirmed pivot within a `24`-bar lookback is the resistance
(`swing_high`).

### Sweep + suppression trigger

For a closed 15m sweep candle immediately followed by a closed confirmation
candle:

1. **Liquidity sweep** — the sweep candle high is above `swing_high`, or within
   `0.15 * ATR(14)` of it, while its close finishes strictly below
   `swing_high`.
2. **Candle suppression**
   ```text
   upper_wick = high - max(open, close)
   body       = abs(close - open)
   range      = high - low
   upper_wick >= 2.0 * body
   close_position <= 0.35 + 0.002 tolerance
   ```
   The tiny `CLOSE_POSITION_TOLERANCE` (default `0.002`, i.e. 0.2% of the
   candle range) absorbs boundary noise without relaxing the wick/volume guards.
3. **Confirmation** (`CONFIRMATION_MODE`):
   * `volume_bearish` — sweep volume `>= 1.3 * SMA(volume, 20)` and the next
     closed candle is bearish.
   * `break_low` — the next closed candle is bearish, breaks below the sweep
     candle's low, and its volume is at least `1.0 * SMA(volume, 20)`.

   The volume SMA includes the candle being evaluated (a standard 20-period
   rolling mean of closed candles).
   * `either` — accept either confirmation.
4. **Trend filter** — the last 1H candle closed below its 1H EMA(200) at the
   confirmation time.

### Long: support-sweep mirror (15m)

The long setup mirrors every short rule:

1. **Support detection** — the latest confirmed Swing Low is found with strict
   fractal logic:
   ```text
   low[i] < min(low[i-3 : i])  and  low[i] < min(low[i+1 : i+4])
   ```
2. **Liquidity sweep** — the sweep candle low is below `swing_low`, or within
   `0.15 * ATR(14)` of it, while its close finishes strictly above
   `swing_low`.
3. **Lower-wick rejection**
   ```text
   lower_wick = min(open, close) - low
   body       = abs(close - open)
   range      = high - low
   lower_wick >= LOWER_WICK_BODY_MULT * body   # default 2.0
   (close - low) / range >= CLOSE_POSITION_MIN - CLOSE_POSITION_TOLERANCE
   ```
4. **Bullish confirmation** (`LONG_CONFIRMATION_MODE`, default `break_high`):
   * sweep volume `>= SWEEP_VOLUME_MULT * SMA(volume, 20)`;
   * the confirmation candle is bullish;
   * its high breaks the sweep candle's high;
   * its volume is at least `BREAK_HIGH_VOLUME_MULT * SMA(volume, 20)`.

   `volume_bullish` relaxes the break-high requirement, while `either` accepts
   either interpretation. The strict `break_high` default requires both volume
   expansions and the structural break.
5. **Trend filter** — the last 1H candle closed above its 1H EMA(200) at the
   confirmation time.

Only completed confirmation candles produce a signal. The signal time is the
confirmation candle's **close**, and the entry is attempted during the next
15-minute interval. No forming candle is ever read.

### Entry, stop, and targets

```text
# Short
stop_price    = max(sweep_high, swing_high) + 0.5 * ATR(14)
stop_distance = stop_price - actual_entry
tp1_price     = actual_entry - 1.5 * stop_distance   # close 50%
tp2_price     = actual_entry - 2.8 * stop_distance   # close remaining 50%
be_sl_price   = actual_entry * (1 - 0.0015)          # after TP1

# Long
stop_price    = min(sweep_low, swing_low) - 0.5 * ATR(14)
stop_distance = actual_entry - stop_price
tp1_price     = actual_entry + 1.5 * stop_distance   # close 50%
tp2_price     = actual_entry + 2.8 * stop_distance   # close remaining 50%
be_sl_price   = actual_entry * (1 + 0.0015)          # after TP1
```

For a short, the stop is a `reduceOnly` stop-market buy and the targets are
`reduceOnly` buy limits. For a long, the stop is a `reduceOnly` stop-market
sell and the targets are `reduceOnly` sell limits. After TP1 fills, the original
stop is canceled and replaced with a side-correct breakeven stop for the
remaining quantity.

### Post-only entry — exchange-correct behavior

A **post-only SELL must rest above the current market** and a **post-only BUY
must rest below it**. The executor therefore:

1. targets a short at `signal_close * (1 - 0.0003)` and a long at
   `signal_close * (1 + 0.0003)`;
2. waits (up to 60 seconds) for a short price to pull back below the sell target
   or a long price to rally above the buy target, making the order a valid maker;
3. submits the post-only order on the correct side and waits for a fill;
4. if unfilled, cancels the remainder and uses a guarded market sell/buy only
   when the current price is within `0.1%` of the signal price;
5. keeps any partial fill and protects it immediately.

This nuance is also modeled in the backtester: a maker short fills when the bar
opens below the limit and trades up through it; a maker long fills when the bar
opens above the limit and trades down through it. Otherwise the simulator
applies the guarded market fallback at the bar open.

---

## 2. Safety model

| Risk | Control |
|---|---|
| Accidentally going live | `TRADING_MODE=live` requires `CONFIRM_LIVE_TRADING=true`; config validation and executor both refuse otherwise |
| Wrong Bybit environment | demo mode calls `enableDemoTrading(True)` and verifies an active `api-demo.bybit.com` endpoint; live mode refuses demo/test endpoints |
| Old ccxt without demo support | explicit, logged fallback to Bybit testnet only when `DEMO_FALLBACK_TO_TESTNET=true` |
| Over-leverage | isolated margin where supported and `MAX_LEVERAGE=3`; notional is capped at `equity * MAX_LEVERAGE` |
| Bybit UTA cross/portfolio account | the API may reject account-level isolated margin; startup logs a clear warning and continues with the account's configured margin mode instead of crashing. Set/verify the account margin mode in Bybit. |
| Oversized loss | `0.5%`–`1%` fixed-fractional risk sizing by default, rounded **down** to exchange steps |
| Unprotected fill | trade persisted before protective orders; stop placed immediately; emergency flatten if the stop cannot be placed |
| Duplicate stops on restart | state reconciliation adopts existing stops by symbol/side/price and cancels duplicates |
| Stale state | atomic JSON writes, `.bak` recovery, corrupt state is fatal rather than silently starting empty |
| Daily drawdown | rolling 24h equity peak drawdown `<= -15%` triggers a 24h halt and optional flatten |
| Loss streak | 3 consecutive full stop-outs triggers a 6h entry cooldown |
| Concurrent exposure | maximum 2 open positions across the universe (configurable; one per symbol, either side) |
| Unknown position | startup orphan policy is explicit: `flatten` (default) or `halt` |
| Exchange errors | rate-limit/transient read retries with backoff; create-order retries are idempotent by client order id and recover order state instead of blindly duplicating |

Daily drawdown uses **account equity**, which already includes realized and
unrealized PnL. The denominator is the peak equity observed in the rolling 24h
window. Equity is sampled at `EQUITY_SAMPLE_SECONDS`; the current equity is
always evaluated even between samples, and prior samples are never overwritten
(so a transient peak is preserved).

On graceful shutdown the default is to **leave managed positions and protective
orders open** and exit. Resting entry orders are canceled, and any untracked fill
created during shutdown is flattened so the process cannot exit with an
unprotected orphan. Set `CLOSE_POSITIONS_ON_SHUTDOWN=true` only if you want all
managed positions flattened too. A `SIGINT`/`SIGTERM` saves state and closes the
exchange client.

---

## 3. Project layout

```text
config.py          Pydantic Settings from env/.env, validation, safety gates
strategy.py        Pure indicators + swing detection + signal detector
risk_manager.py    Sizing, precision, exit plan, drawdown/cooldown gates
state_store.py     Atomic JSON state, pydantic models, reconciliation helpers
executor.py        Async ccxt/Bybit order lifecycle, retries, endpoints
alerts.py          JSON logging + Telegram/Discord webhooks
main.py            Async 15m scheduler, monitor, reconciliation, kill-switches
backtest.py        Event-driven portfolio backtester and metrics
data.py            CSV/Parquet loading and ccxt historical fetch
telemetry.py       Shared funnel counters for live + backtest
reporter.py        Funnel/trade analytics, Markdown/JSON/digest rendering
report.py          Standalone on-demand report CLI
dashboard.py       Zero-dependency local HTTP dashboard and JSON APIs
dashboard/index.html  Self-contained dark-mode dashboard UI
tests/             Unit/end-to-end tests
```

The strategy and risk modules are synchronous and exchange-agnostic. The live
bot and backtester call the same `detect_signals()`, `size_position()`,
`build_exit_plan()`, and risk-gate functions, so logic cannot drift.

State is stored by default at `state/bot_state.json`:

```text
open trades, entry/stop/TP order ids, TP1 status, breakeven stop id,
closed trade history, consecutive loss count, cooldown, kill-switch,
last processed candle per symbol, sampled equity history
```

Writes use `write temp -> fsync -> os.replace`; the previous file is retained as
`.bak`. A corrupt primary is recovered from `.bak`; a corrupt primary and backup
raises `StateCorruptionError` and the bot refuses to trade.

---

## 4. Installation and configuration

### Requirements

* Python 3.11+
* A Bybit account (demo trading is enough)
* API keys with derivatives trading enabled (never withdrawal permission)

```powershell
cd resistance_sweep_bot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS/Linux:

```bash
cd resistance_sweep_bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`. At minimum for demo:

```dotenv
TRADING_MODE=demo
API_KEY=your_demo_key
API_SECRET=your_demo_secret
```

Bybit Demo Trading keys are generated from the **demo trading** UI and are not
the same as live keys. Do not put live keys in a demo configuration.

### Validate config

```powershell
python main.py --check
```

This prints a non-secret summary and the resolved strategy parameters without
connecting to an exchange.

### Demo run

```powershell
$env:TRADING_MODE="demo"
python main.py
```

Expected startup logs include:

* `exchange_connected` with `mode=demo` and the active endpoint;
* `demo_endpoint_verified` if the demo host is active;
* `markets_validated` for the configured linear perpetuals;
* `symbol_setup_complete` after isolated margin and leverage setup;
* `startup_reconciliation` with a report.

If you see `testnet_fallback_enabled`, the installed ccxt did not expose Bybit
Demo Trading and the bot is on testnet, not the demo environment. Upgrade ccxt
or set `DEMO_FALLBACK_TO_TESTNET=false` to fail closed.

### Live run (gated)

Do not do this until demo behavior has been verified over a meaningful sample.

```dotenv
TRADING_MODE=live
CONFIRM_LIVE_TRADING=true
API_KEY=...
API_SECRET=...
```

```powershell
python main.py
```

`Settings` construction fails with a validation error if the confirmation flag is
missing. The executor independently checks it again and also refuses an active
demo/test endpoint in live mode.

### Alerts

Set any of:

```dotenv
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

Notifications are best-effort and never block order management. Every event is
still written as structured JSON to `logs/bot.jsonl`.

---

## 5. Configuration reference

All fields map case-insensitively to environment variables. Lists accept a JSON
array or comma-separated string.

| Variable | Default | Meaning |
|---|---:|---|
| `TRADING_MODE` | `backtest` | `demo`, `live`, or `backtest` |
| `CONFIRM_LIVE_TRADING` | `false` | required true for live |
| `DEMO_FALLBACK_TO_TESTNET` | `true` | allow testnet if ccxt lacks demo |
| `SYMBOLS` | BTC/ETH/SOL USDT perps | ccxt linear swap symbols |
| `HTF_EMA_PERIOD` | `200` | 1H EMA period |
| `SWING_LOOKBACK` | `24` | support/resistance search window |
| `PIVOT_LEFT` / `PIVOT_RIGHT` | `3` / `3` | fractal window |
| `SWEEP_PROXIMITY_ATR` | `0.15` | proximity threshold |
| `UPPER_WICK_BODY_MULT` | `2.0` | short suppression wick/body minimum |
| `CLOSE_POSITION_MAX` | `0.35` | short close must be in bottom 35% |
| `CONFIRMATION_MODE` | `volume_bearish` | short: `volume_bearish`, `break_low`, `either` |
| `LOWER_WICK_BODY_MULT` | `2.0` | long rejection wick/body minimum |
| `CLOSE_POSITION_MIN` | `0.65` | long close must be in top 35% |
| `CLOSE_POSITION_TOLERANCE` | `0.002` | boundary tolerance (0.2% of range) |
| `LONG_CONFIRMATION_MODE` | `break_high` | long: `volume_bullish`, `break_high`, `either` |
| `SWEEP_VOLUME_MULT` | `1.3` | sweep volume / SMA20 (both sides) |
| `BREAK_LOW_VOLUME_MULT` | `1.0` | short confirmation volume / SMA20 |
| `BREAK_HIGH_VOLUME_MULT` | `1.0` | long confirmation volume / SMA20 |
| `STOP_ATR_BUFFER` | `0.5` | stop buffer beyond the sweep extreme |
| `ENABLE_SHORT_STRATEGY` | `true` | enable resistance-sweep shorts |
| `ENABLE_LONG_STRATEGY` | `true` | enable support-sweep longs |
| `RISK_PER_TRADE` | `0.01` | 1% of available USDT |
| `MAX_LEVERAGE` | `3` | 1–3, isolated |
| `MAX_CONCURRENT_POSITIONS` | `2` | total long+short portfolio cap (`MAX_CONCURRENT_SHORTS` still accepted as a legacy alias) |
| `TP1_R_MULTIPLE` / `TP2_R_MULTIPLE` | `1.5` / `2.8` | R targets |
| `TP1_FRACTION` | `0.5` | fixed 50% split |
| `BREAKEVEN_FEE_BUFFER_PCT` | `0.0015` | BE stop below entry |
| `POST_ONLY_TIMEOUT_SECONDS` | `60` | maker wait |
| `MAX_SLIPPAGE_PCT` | `0.001` | market fallback guard |
| `ENTRY_LIMIT_OFFSET_PCT` | `0.0003` | below short / above long confirmation close |
| `DAILY_DRAWDOWN_LIMIT` | `0.15` | 15% rolling equity drawdown |
| `DAILY_DRAWDOWN_HALT_HOURS` | `24` | halt length |
| `DAILY_DRAWDOWN_CLOSE_POSITIONS` | `true` | flatten on breach |
| `MAX_CONSECUTIVE_LOSSES` | `3` | full stop-outs |
| `LOSS_COOLDOWN_HOURS` | `6` | pause length |
| `RECONCILE_ORPHAN_POLICY` | `flatten` | `flatten` or `halt` |
| `REPORT_DIR` | `reports` | Markdown/JSON report output directory |
| `DASHBOARD_ENABLED` | `false` | run the local dashboard beside the bot |
| `DASHBOARD_HOST` | `127.0.0.1` | dashboard bind address |
| `DASHBOARD_PORT` | `8080` | dashboard HTTP port |
| `DASHBOARD_STALE_SECONDS` | `90` | heartbeat age before status becomes STALE |
| `DASHBOARD_STOPPED_SECONDS` | `300` | heartbeat age before status becomes STOPPED |
| `CLOSE_POSITIONS_ON_SHUTDOWN` | `false` | leave positions/stops by default |
| `BACKTEST_MAKER_FEE` / `BACKTEST_TAKER_FEE` | `0.0002` / `0.00055` | simulation and live fee estimate |

Validation rejects impossible combinations, including TP1 >= TP2, a TP split
other than 50/50, both strategies disabled, `MAX_LEVERAGE > 3`, missing
demo/live credentials, and live mode without explicit confirmation.

---

## 6. Backtesting

### Data layout

Either:

```text
data/
  BTC_USDT_USDT/
    15m.csv
    1h.csv
  ETH_USDT_USDT/
    ...
```

or flat files:

```text
data/BTC_USDT_USDT_15m.csv
data/BTC_USDT_USDT_1h.parquet
```

CSV columns: `timestamp,open,high,low,close,volume` (a datetime index is also
accepted). Timestamps are UTC; naive values are interpreted as UTC.

### Fetch from ccxt (public data, no key)

```powershell
python data.py --fetch --since 2024-01-01 --data-dir data
```

or let the backtester fetch automatically:

```powershell
python backtest.py --fetch --since 2024-01-01 --data-dir data
```

### Run

```powershell
python backtest.py `
  --data-dir data `
  --symbols "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT" `
  --start 2024-01-01 `
  --end 2024-12-31 `
  --initial-equity 1000
```

Outputs:

```text
results/backtest_<UTC timestamp>/
  metrics.json
  trades.csv
  trades.json          # full Trade models for the reporter
  exits.csv
  equity_curve.csv
  funnel.json
  run_config.json
  summary.md
```

Metrics: total return %, win rate %, profit factor, expectancy in R, max
drawdown %, annualized Sharpe (365-day crypto convention), fees, trade count,
and a complete trade/exit log. `profit_factor` is written as `null` when there
are no losing trades (mathematically infinite); `summary.md` renders it as
"inf (no losing trades)".

### Simulation assumptions

* Maker fills on a post-only short only when the next bar opens below the
  target and trades up through it; a post-only long requires an open above the
  target and a trade down through it. Otherwise the guarded market fallback is
  at the bar open.
* Stop-first intrabar resolution: if a bar touches both the stop and a TP, the
  stop is assumed hit first.
* Taker fills include `BACKTEST_SLIPPAGE_PCT` against the position; maker exits
  do not.
* Maker/taker fees are applied per leg.
* The 24h drawdown halt and consecutive-loss cooldown are simulated
  portfolio-wide, including the configured total position cap.
* Funding payments, liquidation, partial TP queue position, and market impact are
  **not** modeled. A backtest is a hypothesis, not a live-performance claim.

---

## 7. Automated reporting

Reports are generated automatically:

- at the end of every `backtest.py` run;
- on graceful demo/live shutdown (`SIGINT`/`SIGTERM`);
- immediately when the daily drawdown kill-switch fires;
- at **00:00 UTC** every day during demo/live (rolling 24h report).

Each report is written to `REPORT_DIR` (default `reports/`):

```text
reports/report_<timestamp>.md
reports/report_<timestamp>.json
reports/report_<timestamp>_digest.txt
```

The compact digest is also sent through the configured Telegram/Discord
channels. The JSON has a stable schema for dashboards or notebooks; the Markdown
is designed for human review.

### Funnel

`telemetry.py` tracks every evaluated confirmation candle and the subsequent
entry path:

- candles evaluated and signals generated;
- rejected by the 1H EMA(200) filter;
- no confirmed swing high;
- failed sweep condition;
- failed suppression geometry;
- failed confirmation;
- blocked by max positions, cooldown, kill-switch, reconciliation, or sizing;
- limit-order timeouts, maker entries, and market fallbacks.

The counters live in `BotState.funnel`, are persisted in the state file, and
are mirrored into structured JSONL events (`signal_evaluated`, `entry_blocked`,
`limit_timeout`, `scan_cycle`) so a report can be filtered to a window.

### Trade analytics

`reporter.py` classifies every closed trade as:

- Full Stop-Out;
- TP1 + Breakeven Stop;
- TP1 + TP2 Full Target;
- Kill-Switch/Manual Exit;
- Other.

For each trade and per symbol (`BTC`, `ETH`, `SOL`, and any configured symbol),
the report provides:

- Net PnL ($ and % of the report's starting equity);
- gross PnL vs net PnL;
- exact maker and taker fees where recorded (configured estimates otherwise);
- adverse slippage attribution;
- win rate, profit factor, expectancy in R;
- max drawdown %, average hold duration;
- MAE/MFE in R.

Each trade also gets a chronological narrative covering the swing level,
wick/body ratio, confirmation type, entry method (maker vs guarded market
fallback), and every exit fill with its fee/slippage.

### On-demand reporting

```powershell
python report.py --mode demo --since 7d
python report.py --mode live --since 2024-01-01
python report.py --backtest-dir results/backtest_20260101_120000
```

Optional flags:

```text
--state <path>          override the live state file
--log <path>            override the JSONL event log
--until <ISO UTC>       cap the report window
--output-dir <path>     override REPORT_DIR
--send-alert            send the digest through Telegram/Discord
```

The CLI loads the state/log without needing demo or live API credentials. A
`--since` duration (`7d`, `24h`, `90m`) reads the matching window from rotated
JSONL logs; without a window, the persisted cumulative counters are used. Trade
history is retained up to the state's closed-trade cap, while account-equity
samples are retained for 48 hours by default; a longer `--since` window still
reports all trades but its equity-curve max drawdown is limited to the retained
sample range.

---

## 8. Local web dashboard

The dashboard is a zero-dependency monitor served by Python's `http.server`. It
reads the same state file, JSONL log, and report directory as the bot and never
calls the exchange or mutates trading state. Its only write is a local log-view
watermark for Clear Logs; the audit JSONL remains intact.

Standalone:

```powershell
python dashboard.py
# open http://localhost:8080
```

Options:

```powershell
python dashboard.py --host 127.0.0.1 --port 8080
python dashboard.py --state state/bot_state.json --log logs/bot.jsonl --reports reports
```

Run it automatically beside the bot:

```dotenv
DASHBOARD_ENABLED=true
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8080
```

Then `python main.py` starts the dashboard in a daemon thread. A port conflict
logs a warning and never prevents trading.

The UI includes:

- RUNNING / STALE / STOPPED status, DEMO/LIVE badge, next 15m countdown;
- equity, available balance, 24h net PnL, win rate, open-position count, and
  daily drawdown versus the configured limit;
- per-symbol watchlist cards with the latest 15m outcome and live position /
  tracked-order details;
- a filterable human-readable event feed backed by the structured JSONL log;
- a **Clear Logs** button beside the event filters. It clears the displayed feed
  immediately by writing a local watermark (`logs/.dashboard_clear`) and hides
  older events from subsequent polls. The original JSONL audit log is **not**
  deleted, so trade/risk history remains available to reports and `report.py`;
- a Markdown/JSON report selector.

Signal evaluations now include the exact suppression/confirmation guardrail
values and a human-readable `reason`, so a `failed_suppression` row shows, for
example, `upper_wick_body_ratio 1.6652 < 2.0000; close_position 0.3990 > 0.3520`
instead of only the outcome name.

Read-only JSON endpoints:

```text
GET  /api/status
GET  /api/logs?limit=100
POST /api/logs/clear       # hide older events in the dashboard; audit log retained
GET  /api/reports
GET  /api/reports/<file>
```

The server binds to `127.0.0.1` by default. Changing `DASHBOARD_HOST` to
`0.0.0.0` exposes it on your network; only do that behind a trusted firewall or
reverse proxy because the APIs have no authentication.

---

## 9. Runtime behavior

### Main loop

1. On startup: load state, connect, validate markets, set isolated margin and
   leverage, fetch positions/orders, reconcile, and verify demo/live safety.
2. Scheduler sleeps until the 15m boundary + `CANDLE_CLOSE_DELAY_SECONDS`.
3. For each symbol: fetch 15m and 1H OHLCV, drop the forming candle, and evaluate
   only the newest closed confirmation bar.
4. Mark the candle processed **before** submitting an entry (prevents duplicate
   entries after a crash), then size and execute.
5. A monitor task runs every `MONITOR_INTERVAL_SECONDS`: refreshes equity/PnL,
   evaluates drawdown, detects TP1/TP2/SL fills, moves the stop to breakeven,
   replaces missing protective orders, and flattens untracked positions according
   to policy.
6. `SIGINT`/`SIGTERM` triggers a graceful shutdown; state is saved and the
   exchange session is closed.

`ccxt` Bybit does not implement `fetchPositionMode()`. The executor handles that
`NotSupported` response without a warning per symbol: it inspects Bybit v5
`positionIdx` values (`0` = one-way, `1/2` = hedge legs) when positions exist.
With no open positions, verification is deferred with a single INFO log and is
retried only when a position is available.

### Reconciliation rules

* A tracked open trade with no exchange position is closed as
  `reconciled_exchange_flat` and flagged `needs_review`.
* A tracked pending entry with no position is aborted.
* Existing buy/reduce-only stop orders are adopted; duplicates are canceled.
* Existing TP limits are adopted by price/id; missing TPs are re-placed.
* An exchange position with no tracked trade is an orphan: flatten (default) or
  halt new entries.
* A stop missing for an open position is re-placed immediately; if that fails,
  the position is emergency-flattened.

### State files

`state/bot_state.json` and `state/bot_state.json.bak`. Keep the `state/`
directory on durable local storage. Do not run two bot processes against the same
state file or the same Bybit sub-account. Use a dedicated sub-account (or at least
a dedicated symbol universe): any position in the configured universe without a
tracked bot trade is treated as an orphan and, by default, flattened.

---

## 10. Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers:

* signal causality, pivot confirmation, suppression geometry, trend filter,
  both confirmation modes, and invalid OHLCV;
* sizing, leverage cap, precision, TP/BE levels, drawdown, gates, cooldown;
* atomic state round-trip, backup recovery, reconciliation, orphan handling;
* an end-to-end synthetic backtest with partial TPs and a portfolio position cap;
* funnel aggregation, exit classification, fee/slippage attribution, event-log
  parsing, and Markdown/JSON/digest rendering;
* short/long strategy detection, side-aware sizing/exit geometry, and a
  long-only backtest with partial take-profits;
* Bybit `fetchPositionMode()` `NotSupported` fallback through `positionIdx`,
  including no-open-position startup behavior;
* long-side order placement and state reconciliation;
* dashboard status/log/report builders and a live localhost HTTP API smoke test;
* endpoint detection and order-normalization helpers.

The synthetic fixture is in `tests/synthetic.py` and documents the exact candle
pattern used by the tests.

---

## 11. Operational checklist

Before demo:

- [ ] `python main.py --check` shows the expected mode/symbols.
- [ ] Demo API keys are used, not live keys.
- [ ] Exchange-side leverage is manually set no higher than 3x.
- [ ] Telegram/Discord test alert received.
- [ ] State path is durable and writable.
- [ ] A manual Bybit demo position is **not** open, or orphan policy is understood.

Before live:

- [ ] Demo has run through entries, TP1, TP2, stop-outs, and a restart.
- [ ] Reconciliation after a forced kill during an open trade was tested.
- [ ] Daily drawdown and loss cooldown behavior were observed.
- [ ] Fees/slippage assumptions were checked against fills.
- [ ] `CONFIRM_LIVE_TRADING=true` is set deliberately, not left in a template.
- [ ] Position size / max leverage / symbol constraints are appropriate for the
      account.
- [ ] A human is monitoring alerts during the first sessions.

---

## 12. Known limitations and deliberate choices

* **Bybit-specific**: the executor targets Bybit USDT linear perpetuals. The
  strategy/backtest code is exchange-agnostic, but demo endpoint handling and
  order parameters are Bybit-tested.
* **One-way position mode**: the bot expects one-way mode; it attempts to switch
  a hedged account and fails loudly if that is not possible.
* **Market stop fills**: stop-market slippage is modeled as a configured
  percentage, not order-book depth. Real stop fills can be worse in fast markets.
* **No funding**: perpetual funding is excluded from both PnL and kill-switch
  equity in the backtest. Live equity from the exchange includes funding.
* **No liquidation simulation**: isolated margin plus 1% risk and 3x cap make
  liquidation unlikely, but it is not proven impossible in extreme gaps.
* **Single process**: the JSON state store is single-writer. Use a database or
  distributed lock if you need multi-process orchestration.
* **Bar-level intrabar ordering**: 15m OHLC cannot reveal the true path. The
  backtester resolves stop-first, which is pessimistic by design.
* **Post-only pullback entry**: because a post-only sell below the market is
  invalid, fills are intentionally not guaranteed. The 60s market fallback is
  guarded by the 0.1% slippage limit.

---

## 13. License / risk statement

MIT for the source code. Trading derivatives involves substantial risk of loss.
You are responsible for exchange compliance, API permissions, position sizing,
taxes, and monitoring. The authors provide no warranty and accept no liability for
trading losses.
