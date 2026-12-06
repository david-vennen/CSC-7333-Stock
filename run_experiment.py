# run_experiment.py
import importlib
from experiment_harness import prep_experiment, run

def main(config_module: str):
	mod = importlib.import_module(config_module)
	cfg = mod.config
	splits = getattr(mod,"SPLITS",{})      #ensure the config file has a list of appropriate splits for tickers relevant to timeline of experiment 
	experiment = prep_experiment(cfg)
	result = run(experiment,splits=splits)
	return result

if __name__ == "__main__":
	######
	#TROUBLESHOOTING CONFIGS
	######
	
	#main("experiments.configs.experiment_test_config")
	#main("experiments.configs.troubleshoot_dqn_config")
	#main("experiments.configs.test_config_2_dqn")
	#main("experiments.configs.test_config_2_dqn_agg")
	#main("experiments.configs.test_config_splits")


	#################
	#EXPERIMENT CONFGIS
	#################
	
	#main("experiments.configs.test_config_1")
	#main("experiments.configs.test_config_2")
	#main("experiments.configs.test_config_3")
	main("experiments.configs.test_config_4")
	#main("experiments.configs.test_config_5")
	#main("experiments.configs.test_config_6")
	#main("experiments.configs.test_config_7")
	#main("experiments.configs.test_config_8")
	#main("experiments.configs.test_config_9")
	