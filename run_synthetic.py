#run_synthetic.py
#dry run of the experiment harness on FAKE data (utilities/synthetic_market.py). doing this so I don't have to download 300+ GB of real data

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiment_harness as eh
from simulated_market.allocator import RankedAllocator
from agentic_models.dqn import DQNAgent, DQNConfig
from agentic_models.dqn.train_dqn import add_features
from experiments.performance_metrics import summarize
from utilities.synthetic_market import make_universe

TRAIN_END = "2012-12-31"


def build_frames(n_tickers, n_days, seed):
	"""Fake daily frames with every column both agents need, split chronologically."""
	tickers = [f"FAKE{i}" for i in range(n_tickers)] + ["SPY"]
	frames = add_features(make_universe(tickers=tickers, n_days=n_days, seed=seed))
	for df in frames.values():
		df["ten_year_treasury"] = 4.0     #stand-in for FRED (constant, so it carries no signal)
	train = {t: df[df.index <= TRAIN_END] for t, df in frames.items()}
	test = {t: df[df.index > TRAIN_END] for t, df in frames.items()}
	spy_train, spy_test = train.pop("SPY"), test.pop("SPY")
	return train, test, spy_train, spy_test


def record_rewards(agents, log):
	"""Wrap each (unique) agent's update() so every training reward is logged."""
	for agent in {id(a): a for a in agents.values()}.values():
		original = agent.update
		def wrapped(state, action, reward, next_state, _orig=original):
			log.append(float(reward))
			return _orig(state, action, reward, next_state)
		agent.update = wrapped


def reference_sharpe(portfolio, amount):
	"""Daily Sharpe/drawdown with paycheck deposits removed from the returns (what bug 3 should become)."""
	eq = portfolio.get_equity_curve()
	if eq.empty:
		return None, None
	eq["date"] = pd.to_datetime(eq["datetime"]).dt.normalize()
	daily = eq.groupby("date")["portfolio_value"].last()
	paid = pd.Series(1.0, index=pd.to_datetime(sorted(portfolio._paid_dates)))
	deposits = paid.groupby(daily.index.searchsorted(paid.index)).sum() * amount   #deposit -> first equity day on/after it
	flows = pd.Series(0.0, index=range(len(daily)))
	flows.update(deposits[deposits.index < len(daily)])
	prev = daily.shift(1).to_numpy()
	rets = (daily.to_numpy() - prev - flows.to_numpy()) / prev
	s = summarize(pd.Series(rets[1:], index=daily.index[1:]))
	return s["sharpe"], s["max_drawdown"]


def run_model(name, cfg, train, test):
	if name == "tabularq":
		agents = eh._create_agents(cfg, "tabularq")
	else:
		n_transitions = (len(next(iter(train.values()))) - 1) * len(cfg.tickers)
		agent = DQNAgent.for_harness(train, DQNConfig(
			warmup_steps=500, batch_size=64, eps_decay_steps=n_transitions // 2, seed=cfg.seed,
		))
		agents = {t: agent for t in cfg.tickers}

	rewards = []
	record_rewards(agents, rewards)
	t0 = time.time()
	eh._run_model_loop(cfg, agents, train, eh._make_portfolio(cfg, cfg.train_start), RankedAllocator(), train=True)
	test_port = eh._make_portfolio(cfg, cfg.test_start)
	eh._run_model_loop(cfg, agents, test, test_port, RankedAllocator(), train=False)
	return test_port, np.array(rewards), time.time() - t0


def main():
	p = argparse.ArgumentParser(description="Dry run of the experiment harness on fake data")
	p.add_argument("--days", type=int, default=3000, help="trading days of fake data (starts 2005-01-03)")
	p.add_argument("--tickers", type=int, default=5)
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--plot", default="synthetic_results.png")
	args = p.parse_args()

	train, test, _, spy_test = build_frames(args.tickers, args.days, args.seed)
	test_start = next(iter(test.values())).index.min()
	cfg = eh.ExperimentConfig(
		train_start="2005-01-03", train_end=TRAIN_END,
		test_start=str(test_start.date()), test_end=str(next(iter(test.values())).index.max().date()),
		tickers=list(train), models_to_test=["tabularq", "dqn"],
		starting_cash=10_000.0,
		payday_frequency="weekly", payday_amount=1000.0, payday_anchor="2005-01-03",  #same shape as the real config
		seed=args.seed,
	)
	weeks_in_test = len(pd.date_range(test_start, cfg.test_end, freq="7D"))
	print(f"fake tickers: {cfg.tickers} + SPY | train 2005-01-03..{TRAIN_END} | test {cfg.test_start}..{cfg.test_end}")

	results = {}
	for name in ("tabularq", "dqn"):
		print(f"\nrunning {name} ...", flush=True)
		port, rewards, secs = run_model(name, cfg, train, test)
		results[name] = (port, rewards, secs)

	spy_port = eh._make_portfolio(cfg, cfg.test_start)
	eh._run_spy_control(spy_test, spy_port, "SPY")
	results["spy_control"] = (spy_port, np.array([]), 0.0)

	print("\n" + "=" * 100)
	print(f"{'model':<12}{'final $':>12}{'return':>9}{'sharpe':>9}{'ref sharpe':>11}{'max dd':>9}{'ref dd':>9}"
	      f"{'trades':>8}{'test paychecks':>16}{'0-rewards':>11}")
	for name, (port, rewards, secs) in results.items():
		m = eh._metrics(port, cfg.starting_cash)
		ref_s, ref_dd = reference_sharpe(port, cfg.payday_amount)
		paid = port.total_paydays_received()
		zero = f"{(rewards == 0).mean():.0%}" if len(rewards) else "-"
		fmt = lambda v, f: format(v, f) if v is not None else "-"
		print(f"{name:<12}{m['final_value']:>12,.0f}{m['total_return']:>9.1%}{fmt(m['sharpe'], '>9.2f')}"
		      f"{fmt(ref_s, '>11.2f')}{fmt(m['max_drawdown'], '>9.1%')}{fmt(ref_dd, '>9.1%')}"
		      f"{m['num_trades']:>8}{paid:>16,.0f}{zero:>11}")
	print("=" * 100)
	print(f"expected test paychecks: about {weeks_in_test * cfg.payday_amount:,.0f} ({weeks_in_test} weeks x {cfg.payday_amount:,.0f})")
	print("ref sharpe / ref dd = daily, with paycheck deposits removed from the returns")
	print("0-rewards = share of training rewards that were exactly zero")

	fig, ax = plt.subplots(figsize=(11, 5))
	for name, (port, _, _) in results.items():
		eq = port.get_equity_curve()
		if not eq.empty:
			ax.plot(pd.to_datetime(eq["datetime"]), eq["portfolio_value"], label=name)
	ax.set_title("Test-period equity on fake data (includes paycheck deposits)")
	ax.set_ylabel("portfolio value ($)")
	ax.legend()
	fig.tight_layout()
	fig.savefig(args.plot, dpi=120)
	print(f"plot saved: {args.plot}")


if __name__ == "__main__":
	main()