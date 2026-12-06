#experiment_test_config.py

from experiment_harness import ExperimentConfig

config = ExperimentConfig(
	train_start = "2012-01-01",
	train_end = "2020-12-31",
	test_start = "2021-01-01",
	test_end = "2025-12-31",
	tickers = ["AAPL", "GME", "SPY", "JPM"],
	models_to_test=['''"tabularq",''' "dqn","dqn_aggregate"],
	data_to_include = [],
	starting_cash = 10000,
	payday_frequency = "weekly",
	payday_amount = 1000.00,
	payday_anchor = "2012-01-01",
)

SPLITS ={
	"AAPL":{
		"2014-06-09": 7.0,
		"2020-08-31":4.0
	},
	"GME":{
		"2022-07-22":4.0,
	},
}