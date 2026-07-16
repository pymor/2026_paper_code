import os

CI = os.environ.get('CI', '0') == '1'

if CI:
    print("CI=1 detected: only running basic test cases!")

    DATA_AMOUNT_STEP = 120
    ERA_NT_FACTOR = 51
    ORDER_STEP = 4
    PARAM_GRID = 25


else:
    DATA_AMOUNT_STEP = 1
    ERA_NT_FACTOR = 1020
    ORDER_STEP = 1
    PARAM_GRID = 500
