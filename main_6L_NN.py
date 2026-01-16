
from sampling_6L_NN   import *

import time
import os

start_time = time.time()

SEED = 0


SAMPLER = optuna.samplers.TPESampler( seed = SEED, n_startup_trials= 30, multivariate= True )


study = optuna.create_study( study_name= "auto_sampler_study",  direction="minimize",  storage= "sqlite:///optuna_storage",
                            load_if_exists= True ,sampler = SAMPLER, pruner=optuna.pruners.MedianPruner())    # 1) optimize hyperparameter based on minimization of loss_function

                                                                                                              #2) compute based on a certain SEED to ensure reproducibility
                                                                                                              #3) Also ensure no repeatition of already utilized set of hyperparameter

# Check if there are any completed trials in the study before trying to access best_trial
completed_trials_initial = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

if completed_trials_initial:
    print("Best trial so far (from existing study):")
    print(f"  study.best_trial.value ==  { study.best_trial.value} ")
    print(f"  Best Hyperparameters == {study.best_trial.params}")
else:
    print("No completed trials found in the existing study yet.")


study.optimize( objective , n_trials = 100 , n_jobs = 1   )


print(f"\n\n At last : ")
# Check again after optimization
completed_trials_final = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

if completed_trials_final:
    print(f" study.best_trial.value ==  { study.best_trial.value} ")
    print(f"Best Hyperparameters == {study.best_trial.params}")

