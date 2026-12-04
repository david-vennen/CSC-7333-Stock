#test_config_2.py
#22 tickers instead of 32. 9 years train. 5 years test

from experiment_harness import ExperimentConfig

config = ExperimentConfig(
	train_start = "2012-01-01",
	train_end = "2020-12-31",
	test_start = "2021-01-01",
	test_end = "2025-12-31",
	tickers = [
		'NVDA', 'AAPL', 'MSFT', 'AMZN', 'WMT', 'JPM', 'CAT', 'CVX',
		'CSCO', 'PG', 'GS', 'AXP', 'MCD', 'IBM', 'AMGN', 'DIS', 'BA', 'CRM', 'HON', 'SHW','SPY','GME',
	],
	models_to_test=["tabularq","dqn","dqn_aggregate"],
	data_to_include = [],
	starting_cash = 10000,
	payday_frequency = "weekly",
	payday_amount = 1000.00,
	payday_anchor = "2012-01-01",
)

SPLITS = {
    "NVDA": {
        "2021-07-20": 4.0,
        "2024-06-10": 10.0,
    },e""
    "AAPL": {
        "2014-06-09": 7.0,
        "2020-08-31": 4.0,
    },
    "AMZN": {
        "2022-06-06": 20.0,
    },
    "WMT": {
        "2024-02-26": 3.0,
    },
    "V": {
        "2015-03-19": 4.0,
    },
    "KO": {
        "2012-08-13": 2.0,
    },
    "NKE": {
        "2012-12-26": 2.0,
        "2015-12-24": 2.0,
    },
	"GME":{
		"2022-07022":4.0,
	},
}