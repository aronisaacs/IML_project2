from typing import Tuple

import numpy as np
from helpers import read_data_demo
from knn import run_knn_experiments, run_knn_visualizations
from anomaly import run_anomaly_detection
from trees import run_tree_experiments, run_random_forest, run_xgboost


if __name__ == "__main__":
    np.random.seed(0)

    train_data, _ = read_data_demo("train.csv")
    test_data, _ = read_data_demo("test.csv")

    X_train = train_data[:, :-1].astype(np.float32)
    Y_train = train_data[:, -1].astype(int)

    X_test = test_data[:, :-1].astype(np.float32)
    Y_test = test_data[:, -1].astype(int)

    run_knn_experiments(X_train, Y_train, X_test, Y_test)


    run_knn_visualizations()

    run_anomaly_detection()

    run_tree_experiments()

    run_random_forest()

    run_xgboost()
