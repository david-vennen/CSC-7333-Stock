"""Regression tests for Portfolio.apply_splits (NVDA 10-for-1 on 2024-06-10)."""
import datetime

import pandas as pd
import pytest

from simulated_market.trading_environment import Portfolio

SPLITS = {"NVDA": {"2024-06-10": 10.0}}
FRIDAY = datetime.datetime(2024, 6, 7, 15, 0)


def _ts(hhmm, day="2024-06-10"):
	return pd.Timestamp(f"{day} {hhmm}", tz="America/New_York")


def _shares(p):
	return sum(qty for _, qty, _ in p.stock_holdings.get("NVDA", []))


def _run(p, bars):
	"""bars: (time, price, shares_to_buy). Mirrors the harness: apply_splits, then trade."""
	for hhmm, price, buy in bars:
		p.apply_splits(_ts(hhmm), SPLITS, current_prices={"NVDA": price})
		if buy:
			assert p.buy(_ts(hhmm).to_pydatetime(), "NVDA", buy, price)


def _friday_close(p, price=1200.0):
	p.apply_splits(_ts("19:55", "2024-06-07"), SPLITS, current_prices={"NVDA": price})


@pytest.mark.parametrize("basis", [1200.0, 300.0, 2000.0])
def test_held_shares_split_once_whatever_the_cost_basis(basis):
	"""300 = lot bought long ago (gained 4x); 2000 = lot bought high (fell 40%)."""
	p = Portfolio(1_000_000.0)
	assert p.buy(FRIDAY, "NVDA", 10, basis)
	_friday_close(p)
	_run(p, [("04:00", 120.0, 0), ("04:05", 121.0, 0), ("04:10", 119.0, 0)])
	assert _shares(p) == 100


def test_buy_after_first_bar_of_split_day_is_not_multiplied():
	"""The bug behind the Dec 4 spikes: no shares at the first bar, buy at the post-split price."""
	p = Portfolio(1_000_000.0)
	_friday_close(p)
	_run(p, [("04:00", 120.0, 0), ("04:05", 120.0, 10), ("04:10", 121.0, 0)])
	assert _shares(p) == 10


def test_held_plus_bought_more_on_split_day():
	p = Portfolio(1_000_000.0)
	assert p.buy(FRIDAY, "NVDA", 10, 1200.0)
	_friday_close(p)
	_run(p, [("04:00", 120.0, 0), ("04:05", 120.0, 10), ("04:10", 121.0, 0)])
	assert _shares(p) == 110


def test_split_waits_for_price_drop_mid_day():
	p = Portfolio(1_000_000.0)
	assert p.buy(FRIDAY, "NVDA", 10, 1200.0)
	_friday_close(p)
	_run(p, [("04:00", 1200.0, 0), ("04:05", 1199.0, 0)])
	assert _shares(p) == 10
	_run(p, [("09:30", 121.0, 0), ("09:35", 122.0, 0)])
	assert _shares(p) == 100


def test_split_adjusted_data_is_never_split():
	"""If the price never drops, the data is already adjusted: don't multiply shares."""
	p = Portfolio(1_000_000.0)
	assert p.buy(FRIDAY, "NVDA", 10, 120.0)
	_friday_close(p, 120.0)
	_run(p, [("04:00", 120.5, 0), ("09:30", 121.0, 0), ("15:55", 122.0, 0)])
	assert _shares(p) == 10


def test_without_prices_applies_once_on_split_date():
	p = Portfolio(1_000_000.0)
	assert p.buy(FRIDAY, "NVDA", 10, 1200.0)
	p.apply_splits(_ts("04:00"), SPLITS)
	p.apply_splits(_ts("04:05"), SPLITS)
	assert _shares(p) == 100
