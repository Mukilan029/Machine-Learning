"""Compare two Iris classifiers on identical held-out examples."""
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def compare(seed=42):
    iris = load_iris()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(iris.data, iris.target))
    models = {
        "Decision tree": DecisionTreeClassifier(random_state=seed),
        "Five neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    }
    for name, model in models.items():
        predictions = cross_val_predict(model, iris.data, iris.target, cv=folds)
        yield name, accuracy_score(iris.target, predictions), confusion_matrix(iris.target, predictions)


if __name__ == "__main__":
    print("Rows = actual, columns = predicted. Order: setosa, versicolor, virginica.")
    for name, accuracy, matrix in compare():
        print(f"\n{name}  {accuracy:.1%} correct")
        print(matrix)
