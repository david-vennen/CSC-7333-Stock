#test_config_splits.py
#checking the equity curve around NVDA june 2024 split

from experiment_harness import ExperimentConfig

config = ExperimentConfig(
	train_start = "2024-01-01",
	train_end = "2024-04-30",
	test_start = "2024-05-01",
	test_end = "2024-06-30",
	tickers = [
		'NVDA','SPY',
	],
	models_to_test=["tabularq","dqn","dqn_aggregate"],
	data_to_include = [],
	starting_cash = 10000,
	payday_frequency = "weekly",
	payday_amount = 1000.00,
	payday_anchor = "2024-01-01",
)

SPLITS = {
    "NVDA": {
        "2021-07-20": 4.0,
        "2024-06-10": 10.0,
    },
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
		"2022-07-22":4.0,
	},
}