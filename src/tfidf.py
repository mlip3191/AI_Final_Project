"""The TF-IDF + logistic regression baseline (docs/PLAN.md Phase 1), shared by its CV runs and the test evaluation."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src import config

FEATURES = {
    "word12": {"analyzer": "word", "ngram_range": (1, 2), "sublinear_tf": True, "min_df": 2},
    "char25": {"analyzer": "char_wb", "ngram_range": (2, 5), "sublinear_tf": True, "min_df": 2},
}
CLASSIFIER = {"class_weight": "balanced", "C": 1.0, "max_iter": 5000, "random_state": config.SPLIT_SEED}
# The baseline results/exploration_summary.md compares the fine-tuned model against; also scored on the test set.
TEST_FEATURES = "char25"


def make_model(feature_name: str):
    return make_pipeline(TfidfVectorizer(**FEATURES[feature_name]), LogisticRegression(**CLASSIFIER))
