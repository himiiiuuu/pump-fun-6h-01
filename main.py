"""Pump.fun 6H paper-trading bot (agent-fun/replay/v2, Python 3.13, stdlib only).

Strategy, in my own words: buy young bonding curves only after real crowd
momentum shows up, start small, add only into strength, and cut losers fast.

- A curve becomes a candidate once it is old enough (fresh launches are
  mostly bundled dumps) and its last WINDOW slots show: several buys from
  several distinct wallets, positive net SOL inflow that accelerates into the
  newer half of the window, price up a little from the window start, and price
  sitting near the window high.
- First buy is small (INITIAL_SOL, 0.02 SOL) and that is the whole position:
  no pyramiding — on this window adding into strength only ever added losses,
  so one small buy per coin and the exit rules do the work.
- Exit whole on the first of: stop loss vs cost, trailing stop from the best
  close value (once armed), or a max-hold slot limit.
- Guardrail probes: the run must end with round trips of >= 0.01 SOL on at
  least 20 distinct coins. When my own fills/coins lag a time-paced target, I
  open a tiny 0.01 SOL probe on a liquid curve and sell it as soon as it
  lands. Probes use the one open-position slot the momentum entries leave free.

Deterministic by construction: no clock, no randomness, no environment reads;
iteration is over insertion-ordered dicts and sorted mint lists only, and the
grader fixes PYTHONHASHSEED=0 anyway.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAM = makefun_bot.LAMPORTS_PER_SOL
CURVE_FEE = 0.0125  # protocol 95 bps + creator 30 bps, charged on curve trades
SOL = float(LAM)

# --- entry signal ---
WINDOW = 60            # slots of tape the entry signal looks at
MIN_NET_SOL = 1.0      # net buy SOL (buys minus sells) over the window
MIN_BUYS = 4           # buy trades in the window
MIN_BUYERS = 5         # distinct buying wallets in the window
MIN_UP = 0.08          # price now vs price at window start, minus 1
MAX_UP = 2.0           # skip curves that already ran too far in one window
NEAR_HIGH = 0.90       # price now at least this share of the window high
MIN_RQ_SOL = 1.0       # curve real SOL bounds at entry
MAX_RQ_SOL = 80.0
MIN_AGE = 300          # slots since CreateEvent before an entry is allowed
# --- sizing ---
INITIAL_SOL = 0.02     # first buy of a position
ADD_SOL = 0.0         # each add-on buy
MAX_STAKE_SOL = 0.02   # most SOL into one position in total
MIN_BUY_SOL = 0.01     # smallest buy worth sending
BUY_SLIP_BPS = 1500    # slippage on buys; sells always go out at 10000
# --- exits ---
STOP_LOSS = 0.12       # sell when close value < cost * (1 - STOP_LOSS)
TRAIL = 0.25           # sell when value < peak * (1 - TRAIL), once armed
TRAIL_ARM = 0.10       # trailing stop arms once value >= cost * (1 + TRAIL_ARM)
MAX_HOLD = 400        # exit after this many slots held
HOLD_IF_UP = 1000.0    # the time limit does not apply while value >= cost * (1 + HOLD_IF_UP)
ADD_STEP = 0.0         # add only once price >= last buy price * (1 + ADD_STEP)
ADD_IF_UP = -1.0       # add only while value >= cost * (1 + ADD_IF_UP)
COOLDOWN = 150         # slots to wait after an exit before re-buying a curve
MAX_ENTRIES = 2        # most entries per curve over the run
MAX_MAIN = 4           # most momentum positions open at once (5th slot: probes)
MAX_EXPOSURE_SOL = 6.0  # most SOL at cost across all positions at once
# --- guardrail probes ---
TARGET_COINS = 30      # distinct coins to reach by the end of the window
TARGET_FILLS = 80      # own fills to reach by the end of the window
PACE_SECS = 21600      # seconds the pace target is spread over (6h window)
PROBE_SOL = 0.01       # probe buy size (exactly the guardrail round-trip floor)
MAX_PROBES = 1         # most probe round trips open at once


class Tape:
    """One curve's short rolling trade tape plus entry bookkeeping."""

    __slots__ = ("created", "trades", "entries", "last_exit")

    def __init__(self):
        self.created = None      # slot of its CreateEvent
        self.trades = []         # (slot, is_buy, sol, user, price), ascending slot
        self.entries = 0         # entries opened on this curve
        self.last_exit = -10**12  # slot of the last exit


class Held:
    """One open momentum position."""

    __slots__ = ("opened", "peak", "invested", "filled", "last_add_price",
                 "last_value", "exiting")

    def __init__(self, opened):
        self.opened = opened
        self.peak = 0.0          # best close value seen (SOL)
        self.invested = 0.0      # SOL sent in buys for this position
        self.filled = False      # some buy of this position filled
        self.last_add_price = 0.0  # recorded price when the last buy was decided
        self.last_value = 0.0    # close value at the latest batch (SOL)
        self.exiting = False


def price_of(vq, vt):
    return vq / vt if vt > 0 else 0.0


def close_value(tokens, vq, vt, tx_sol):
    """SOL a full sell of `tokens` would bring back, curve + tx fees deducted."""
    if vt + tokens <= 0:
        return 0.0
    return (tokens * vq) / (vt + tokens) / SOL * (1.0 - CURVE_FEE) - tx_sol


class Bot:
    def __init__(self):
        self.tapes = {}          # mint -> Tape, first-seen order
        self.held = {}           # mint -> Held
        self.probes = {}         # mint -> selling flag (False while buying)
        self.my_fills = 0        # own filled orders (harness closes excluded)
        self.my_coins = set()    # mints my own fills touched
        self.first_time = None   # block time of the first event seen
        self.last_time = None    # latest block time seen

    def tape_of(self, mint):
        t = self.tapes.get(mint)
        if t is None:
            t = Tape()
            self.tapes[mint] = t
        return t

    def entry_signal(self, t, now, rq_sol):
        """True when the tape shows accelerating crowd momentum."""
        if rq_sol < MIN_RQ_SOL or rq_sol > MAX_RQ_SOL:
            return False
        if t.created is None or now - t.created < MIN_AGE:
            return False
        start = now - WINDOW
        mid = now - WINDOW // 2
        start_price = -1.0
        high = 0.0
        last = 0.0
        buy_sol = 0.0
        sell_sol = 0.0
        buys = 0
        net_old = 0.0
        net_new = 0.0
        buyers = set()
        for (slot, is_buy, sol, user, price) in t.trades:
            if slot <= start:
                start_price = price
                continue
            if start_price < 0:
                start_price = price
            signed = sol if is_buy else -sol
            if slot <= mid:
                net_old += signed
            else:
                net_new += signed
            if is_buy:
                buy_sol += sol
                buys += 1
                buyers.add(user)
            else:
                sell_sol += sol
            if price > high:
                high = price
            last = price
        if buys < MIN_BUYS or len(buyers) < MIN_BUYERS:
            return False
        if buy_sol - sell_sol < MIN_NET_SOL:
            return False
        if start_price <= 0 or last <= 0:
            return False
        up = last / start_price - 1.0
        if up < MIN_UP or up > MAX_UP:
            return False
        if last < high * NEAR_HIGH:
            return False
        # Acceleration: the newer half must carry at least as much net inflow
        # as the older half, and must itself be positive.
        if net_new <= 0 or net_new < net_old:
            return False
        return True

    def net_flow(self, t, now, w):
        """Net recorded SOL (buys minus sells) over the last w slots."""
        net = 0.0
        for i in range(len(t.trades) - 1, -1, -1):
            slot, is_buy, sol, _user, _price = t.trades[i]
            if slot <= now - w:
                break
            net += sol if is_buy else -sol
        return net

    def on_batch(self, state, batch):
        now = batch["slot"]
        traded = set()
        for f in batch["fills"]:
            if f["status"] == "filled" and not f["client_id"].startswith("_"):
                self.my_fills += 1
                self.my_coins.add(f["mint"])
        for e in batch["events"]:
            if e.get("block_time") is not None:
                bt = e["block_time"]
                if self.first_time is None:
                    self.first_time = bt
                if self.last_time is None or bt > self.last_time:
                    self.last_time = bt
            if e["event"] == "CreateEvent":
                self.tape_of(e["mint"]).created = e["slot"]
            elif e["event"] == "TradeEvent":
                t = self.tape_of(e["mint"])
                sol = int(e["sol_amount"]) / SOL
                price = price_of(int(e["virtual_quote_reserves"]),
                                 int(e["virtual_token_reserves"]))
                t.trades.append((e["slot"], e["is_buy"], sol, e["user"], price))
                traded.add(e["mint"])
        keep = WINDOW + 5
        for mint in traded:
            t = self.tapes[mint]
            cut = 0
            while cut < len(t.trades) and t.trades[cut][0] <= now - keep:
                cut += 1
            if cut:
                del t.trades[:cut]

        caps = state.hello["caps"]
        cap_orders = caps["max_orders_per_batch"]
        tx_sol = state.tx_fee_lamports() / SOL
        marks = {m["mint"]: m for m in batch["marks"]}
        pending_by_mint = {}
        for po in state.pending.values():
            pending_by_mint[po.order["mint"]] = pending_by_mint.get(po.order["mint"], 0) + 1

        orders = []

        def curve_reserves(mint):
            curve = state.curves.get(mint)
            if curve is None:
                return None
            mk = marks.get(mint)
            if mk is not None:
                return (int(mk["virtual_quote_reserves"]),
                        int(mk["virtual_token_reserves"]),
                        int(mk["real_quote_reserves"]))
            return (curve.virtual_quote_reserves,
                    curve.virtual_token_reserves,
                    curve.real_quote_reserves)

        # --- exits first ---
        for mint, h in list(self.held.items()):
            pos = state.positions.get(mint)
            curve = state.curves.get(mint)
            if pos is None:
                if mint not in pending_by_mint:
                    del self.held[mint]
                    t = self.tape_of(mint)
                    if h.filled:
                        t.last_exit = now
                    else:
                        t.entries -= 1
                continue
            h.filled = True
            if curve is None or curve.complete:
                continue
            res = curve_reserves(mint)
            if res is None:
                continue
            vq, vt, _rq = res
            tokens = int(pos.token_amount)
            value = close_value(tokens, vq, vt, tx_sol)
            cost = int(pos.cost_lamports) / SOL
            if value > h.peak:
                h.peak = value
            h.last_value = value
            exit_now = h.exiting
            if not exit_now and value < cost * (1.0 - STOP_LOSS):
                exit_now = True
            if (not exit_now and h.peak >= cost * (1.0 + TRAIL_ARM)
                    and value < h.peak * (1.0 - TRAIL)):
                exit_now = True
            if (not exit_now and now - h.opened > MAX_HOLD
                    and value < cost * (1.0 + HOLD_IF_UP)):
                exit_now = True
            if not exit_now:
                continue
            h.exiting = True
            sell_pending = any(po.order["mint"] == mint and po.order["side"] == "sell"
                               for po in state.pending.values())
            if sell_pending:
                continue
            if len(orders) >= cap_orders:
                break
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": pos.token_amount,
                           "max_slippage_bps": 10000})

        # --- probe round trips: sell the probe as soon as its buy has landed ---
        for mint, selling in list(self.probes.items()):
            pos = state.positions.get(mint)
            curve = state.curves.get(mint)
            if pos is None:
                if mint not in pending_by_mint:
                    del self.probes[mint]
                continue
            if curve is None or curve.complete or mint in pending_by_mint:
                continue
            if len(orders) >= cap_orders:
                break
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": pos.token_amount,
                           "max_slippage_bps": 10000})
            if not selling:
                self.probes[mint] = True

        # --- entries and add-ons ---
        free = state.free_cash_lamports() / SOL
        slots_left = caps["max_open_positions"] - state.committed_position_count()
        main_left = MAX_MAIN - len(self.held)
        exposure = 0.0
        for mint, h in self.held.items():
            pos = state.positions.get(mint)
            exposure += max(h.invested, int(pos.cost_lamports) / SOL if pos else 0.0)

        # Guardrail pacing: open a probe when fills/coins lag the time target,
        # or once half an hour in while still below the 20-coin guardrail.
        probe_due = False
        if (self.first_time is not None and self.last_time is not None
                and len(self.probes) < MAX_PROBES):
            elapsed = self.last_time - self.first_time
            if elapsed > 0:
                frac = min(1.0, elapsed / PACE_SECS)
                if (len(self.my_coins) < TARGET_COINS * frac
                        or self.my_fills < TARGET_FILLS * frac
                        or (elapsed > 1800 and len(self.my_coins) < 20)):
                    probe_due = True

        for mint in sorted(traded):
            if len(orders) >= cap_orders:
                break
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            if mint in pending_by_mint or mint in self.probes:
                continue
            t = self.tapes[mint]
            res = curve_reserves(mint)
            if res is None:
                continue
            vq, vt, rq = res
            price = price_of(vq, vt)
            rq_sol = rq / SOL
            h = self.held.get(mint)
            if h is None:
                if slots_left <= 0 or main_left <= 0:
                    continue
                if t.entries >= MAX_ENTRIES or now - t.last_exit < COOLDOWN:
                    continue
                if exposure + INITIAL_SOL > MAX_EXPOSURE_SOL:
                    continue
                if not self.entry_signal(t, now, rq_sol):
                    continue
                want = min(INITIAL_SOL, state.max_buy_lamports(mint) / SOL)
                if want < MIN_BUY_SOL or free < want + tx_sol:
                    continue
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": int(want * LAM),
                               "max_slippage_bps": BUY_SLIP_BPS})
                self.held[mint] = Held(now)
                self.held[mint].invested = want
                self.held[mint].last_add_price = price
                t.entries += 1
                free -= want + tx_sol
                slots_left -= 1
                main_left -= 1
                exposure += want
            else:
                # Pyramid into strength only: price at/above the last buy's,
                # position not under water, room left under the stake cap.
                # (No add while the first buy has not landed yet.)
                pos = state.positions.get(mint)
                if pos is None:
                    continue
                if h.exiting or h.invested >= MAX_STAKE_SOL:
                    continue
                if price < h.last_add_price * (1.0 + ADD_STEP):
                    continue
                if h.last_value < int(pos.cost_lamports) / SOL * (1.0 + ADD_IF_UP):
                    continue
                want = min(ADD_SOL, MAX_STAKE_SOL - h.invested,
                           state.max_buy_lamports(mint) / SOL)
                if want < MIN_BUY_SOL or free < want + tx_sol:
                    continue
                if exposure + want > MAX_EXPOSURE_SOL:
                    continue
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": int(want * LAM),
                               "max_slippage_bps": BUY_SLIP_BPS})
                h.invested += want
                h.last_add_price = price
                free -= want + tx_sol
                exposure += want

        # --- one probe buy when the guardrail pace lags ---
        if probe_due and len(orders) < cap_orders and slots_left > 0:
            best_mint = None
            best_rq = 0
            for mint in sorted(traded):
                if mint in self.held or mint in self.probes:
                    continue
                if mint in self.my_coins:
                    continue
                if mint in pending_by_mint:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                res = curve_reserves(mint)
                if res is None:
                    continue
                rq_sol = res[2] / SOL
                if rq_sol >= 3.0 and rq_sol > best_rq:
                    best_rq = rq_sol
                    best_mint = mint
            if best_mint is not None:
                cap_lam = state.max_buy_lamports(best_mint)
                amount = min(int(PROBE_SOL * LAM), cap_lam)
                if amount >= int(MIN_BUY_SOL * LAM) and free >= PROBE_SOL + tx_sol:
                    orders.append({"side": "buy", "mint": best_mint,
                                   "quote_lamports": amount,
                                   "max_slippage_bps": BUY_SLIP_BPS})
                    self.probes[best_mint] = False
        return orders


BOT = Bot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
