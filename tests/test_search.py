from tiny_search import TinySearch
import pytest

DOCS = [
    {"course": "llm", "section": "General", "question": "How to install docker?", "text": "Use docker desktop."},
    {"course": "llm", "section": "General", "question": "Can I join late?", "text": "Yes, you can still join."},
    {"course": "ml", "section": "Module 6", "question": "What is XGBoost?", "text": "A gradient boosting library."},
]


@pytest.fixture
def index():
    idx = TinySearch(text_fields=["section", "question", "text"]).fit(DOCS)
    return idx


def test_finds_relevant_doc(index):
    assert index.search("docker")[0]["question"] == "How to install docker?"