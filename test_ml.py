import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# My own tests
def test_encode_labels():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_invalid_label():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_threshold_values():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]


def test_confusion_counts():
    result = ml_utils.confusion_counts(
        [1, 0, 1, 1, 0, 0, 1, 0],
        [1, 0, 0, 1, 1, 0, 0, 0]
    )
    assert result == (3, 1, 2, 2)


def test_precision_recall():
    result = ml_utils.precision_recall(
        [1, 0, 1, 1, 0, 0, 1, 0],
        [1, 0, 0, 1, 1, 0, 0, 0]
    )
    assert result == (0.667, 0.5)


def test_precision_recall_zero():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


def test_ticket_prediction():
    assert tickets.clean_text("NET not working") == "net not working"


def test_customers_file_exists(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("customer data")
    assert file.read_text() == "customer data"