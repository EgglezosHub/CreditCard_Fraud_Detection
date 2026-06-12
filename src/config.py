import os

#paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "creditcard.csv")

#constants
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CLUSTERS = 5
TARGET_COL = "Class"