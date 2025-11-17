import numpy as np
import faiss
from numpy.typing import NDArray
from typing import Optional, Tuple, List, Dict

# -------------------------------
# Semantic Type Aliases
# -------------------------------
TrainingSamples = NDArray[np.float32]     # shape (N, d)
TrainingLabels  = NDArray[np.int_]        # shape (N,)
TestSamples     = NDArray[np.float32]     # shape (M, d)
PredictedLabels = NDArray[np.int_]        # shape (M,)
Distances       = NDArray[np.float32]     # shape (M, k)
NeighborIdx     = NDArray[np.int64]       # shape (M, k)
# -------------------------------


class KNNClassifier:
    def __init__(self, k: int, distance_metric: str = "l2") -> None:
        self.k: int = k
        self.distance_metric: str = distance_metric

        # these are set during fit()
        self.X_train: Optional[TrainingSamples] = None
        self.Y_train: Optional[TrainingLabels] = None
        self.index: Optional[faiss.Index] = None

    # ------------------------------------------------------------

    def fit(self, X_train: TrainingSamples, Y_train: TrainingLabels) -> None:
        """
        Store training data and build a FAISS index.
        X_train: (N, d)
        Y_train: (N,)
        """
        self.X_train = X_train.astype(np.float32)
        self.Y_train = Y_train

        d = self.X_train.shape[1]

        if self.distance_metric == "l2":
            self.index = faiss.index_factory(d, "Flat", faiss.METRIC_L2)
        elif self.distance_metric == "l1":
            self.index = faiss.index_factory(d, "Flat", faiss.METRIC_L1)
        else:
            raise NotImplementedError(f"Unknown metric: {self.distance_metric}")

        self.index.add(self.X_train)

    # ------------------------------------------------------------

    def knn_distance(self, X: TestSamples) -> Tuple[Distances, NeighborIdx]:
        """
        Compute kNN distances using FAISS.
        X: (M, d)
        Returns:
            distances: (M, k)
            indices:   (M, k)
        """
        X = X.astype(np.float32)
        assert self.index is not None

        distances, indices = self.index.search(X, self.k)
        return distances, indices

    # ------------------------------------------------------------

    def predict(self, X: TestSamples) -> PredictedLabels:
        """
        Predict labels for a batch of test samples.
        X: (M, d)
        Returns:
            predictions: (M,)
        """
        X = X.astype(np.float32)
        assert self.Y_train is not None

        # Step 1: k nearest neighbors
        _, indices = self.knn_distance(X)

        # Step 2: neighbor labels
        neighbor_labels: NDArray[np.int_] = self.Y_train[indices]  # (M, k)

        # Step 3: majority vote for each row
        predictions = np.apply_along_axis(
            lambda row: np.bincount(row).argmax(),
            axis=1,
            arr=neighbor_labels
        )

        return predictions

    # ------------------------------------------------------------


def evaluate_single_knn(
    k: int,
    metric: str,
    X_train: TrainingSamples,
    Y_train: TrainingLabels,
    X_test: TestSamples,
    Y_test: TrainingLabels
) -> float:
    model = KNNClassifier(k=k, distance_metric=metric)
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    return float(np.mean(preds == Y_test))


def evaluate_knn_grid(
    k_values: List[int],
    metrics: List[str],
    X_train: TrainingSamples,
    Y_train: TrainingLabels,
    X_test: TestSamples,
    Y_test: TrainingLabels
) -> Dict[str, List[float]]:
    results: Dict[str, List[float]] = {m: [] for m in metrics}
    for metric in metrics:
        for k in k_values:
            acc = evaluate_single_knn(k, metric, X_train, Y_train, X_test, Y_test)
            results[metric].append(acc)
    return results


def run_knn_experiments(
    X_train: TrainingSamples,
    Y_train: TrainingLabels,
    X_test: TestSamples,
    Y_test: TrainingLabels
) -> None:
    k_values = [1, 10, 100, 1000, 3000]
    metrics = ["l1", "l2"]

    results = evaluate_knn_grid(k_values, metrics, X_train, Y_train, X_test, Y_test)
    print_knn_accuracy_grid(k_values, results)


def print_knn_accuracy_grid(
    k_values: list[int],
    results: dict[str, list[float]]
) -> None:
    """
    Prints a clean, aligned accuracy table with grid lines.
    """

    # Column widths
    col_k = 6
    col_acc = 10

    # Header
    print("\n" + "=" * (col_k + 2 * col_acc + 7))
    print(" " * ((col_k + 2 * col_acc + 7 - 21) // 2) + "kNN Accuracy Table")
    print("=" * (col_k + 2 * col_acc + 7))

    # Column titles
    print(f"+{'-'*col_k}+{'-'*col_acc}+{'-'*col_acc}+")
    print(f"|{'k'.center(col_k)}|{'L1'.center(col_acc)}|{'L2'.center(col_acc)}|")
    print(f"+{'='*col_k}+{'='*col_acc}+{'='*col_acc}+")

    # Table rows
    for i, k in enumerate(k_values):
        l1 = f"{results['l1'][i]:.3f}"
        l2 = f"{results['l2'][i]:.3f}"
        print(f"|{str(k).center(col_k)}|{l1.center(col_acc)}|{l2.center(col_acc)}|")
        print(f"+{'-'*col_k}+{'-'*col_acc}+{'-'*col_acc}+")



def run_knn_visualizations() -> None:
    return None
