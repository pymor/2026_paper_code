import os

from pymor.parameters.base import Parameters

CI = os.environ.get('CI', '0') == '1'
QUICKTEST = os.environ.get('QUICKTEST', '0') == '1'

if CI:
    print("CI=1 detected: only running basic test cases!")

    T = 0.5
    REFINE = False
    DT = 0.0005
    PARAMETER_RANGE = (0.1, 1.)

    MAX_NUM_PODDEIM_TRAINING_MUS = 4
    NUM_PODDEIM_TRAINING_MUS_STEP = 1
    MAX_NUM_ML_TRAINING_MUS = 4
    NUM_DETERMINISTIC_TRAINING_MUS = 2
    NUM_RANDOM_TRAINING_MUS = MAX_NUM_ML_TRAINING_MUS - NUM_DETERMINISTIC_TRAINING_MUS
    NUM_TEST_MUS = 2

    POD_TOL = 1e-3
    HAPOD_SLICES = 2

    # Machine learning
    ML_INPUT_SCALING = True
    ML_OUTPUT_SCALING = True
    ML_NUM_ROM_TRAINING_MUS = 4
    ML_TIME_SUBSAMPLE = 2
    ML_ONLY_FINAL = True
    ML_NN_EPOCHS = 10
    ML_EVAL_STEPS = 50

elif QUICKTEST:
    print("QUICKTEST=1 detected: only running coarse experiments!")

    T = 8
    REFINE = False
    DT = 0.001
    PARAMETER_RANGE = (0.01, 1.)

    MAX_NUM_PODDEIM_TRAINING_MUS = 11
    NUM_PODDEIM_TRAINING_MUS_STEP = 2
    MAX_NUM_ML_TRAINING_MUS = 30
    NUM_DETERMINISTIC_TRAINING_MUS = 6
    NUM_RANDOM_TRAINING_MUS = MAX_NUM_ML_TRAINING_MUS - NUM_DETERMINISTIC_TRAINING_MUS
    NUM_TEST_MUS = 10

    POD_TOL = 1e-4
    HAPOD_SLICES = 20

    # Machine learning
    ML_INPUT_SCALING = True
    ML_OUTPUT_SCALING = True
    ML_NUM_ROM_TRAINING_MUS = 200
    ML_TIME_SUBSAMPLE = 10
    ML_ONLY_FINAL = False
    ML_NN_EPOCHS = 100
    ML_EVAL_STEPS = 50

else:
    T = 8
    REFINE = True
    DT = 0.0005
    PARAMETER_RANGE = (0.01, 1.)

    MAX_NUM_PODDEIM_TRAINING_MUS = 11
    NUM_PODDEIM_TRAINING_MUS_STEP = 1
    MAX_NUM_ML_TRAINING_MUS = 30
    NUM_DETERMINISTIC_TRAINING_MUS = 6
    NUM_RANDOM_TRAINING_MUS = MAX_NUM_ML_TRAINING_MUS - NUM_DETERMINISTIC_TRAINING_MUS
    NUM_TEST_MUS = 20

    POD_TOL = 1e-4
    HAPOD_SLICES = 20

    # Machine learning
    ML_INPUT_SCALING = True
    ML_OUTPUT_SCALING = True
    ML_NUM_ROM_TRAINING_MUS = 200  # additional training mus for ROM-based ML
    ML_TIME_SUBSAMPLE = 10  # subsample every Nth time step for time_vectorized=False (NN)
    ML_ONLY_FINAL = False  # skip intermediate training sizes, only evaluate with all data
    ML_NN_EPOCHS = 1000
    ML_EVAL_STEPS = 10

ML_METHODS = [
    ('vkoga', True),   # (method, time_vectorized)
    ('nn', False),
    ('gpr', True),
]

parameters = Parameters({'mu': 1})
parameter_space = parameters.space(PARAMETER_RANGE)

training_mus = parameter_space.sample_logarithmic_uniformly(NUM_DETERMINISTIC_TRAINING_MUS)
random_training_mus = parameter_space.sample_logarithmic_randomly(NUM_RANDOM_TRAINING_MUS)

# make sure that our random test parameters are sorted
test_mus = [parameters.parse(mu)
            for mu in sorted(mu['mu'] for mu in parameter_space.sample_logarithmic_randomly(NUM_TEST_MUS))]
