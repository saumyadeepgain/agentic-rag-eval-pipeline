import pytest

from scripts.retrieval_baseline import evaluate


def sample():
    return {
        "question": "orchard",
        "query_id": "q",
        "gold_doc_ids": ["B"],
        "metadata": {"domain": "example"},
    }


def test_ranking_uses_text_not_identifier():
    docs = [{"doc_id": "A", "text": "orchard"}, {"doc_id": "B", "text": "orange"}]
    assert "| Overall | 1 | 0.000 | 0.000 | 0.000 | 0.000 |" in evaluate(docs, [sample()])
    docs.reverse()
    docs[0]["text"] = "orchard"
    assert "| Overall | 1 | 1.000 | 1.000 | 1.000 | 1.000 |" in evaluate(docs, [sample()])


def test_missing_gold_document_fails_loudly():
    with pytest.raises(ValueError, match="documents for q"):
        evaluate([{"doc_id": "A", "text": "orchard"}], [sample()])
