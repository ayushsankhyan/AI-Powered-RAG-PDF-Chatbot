from evals.retrieval_benchmark import evaluate


def test_bundled_document_retrieval_quality_baseline():
    result = evaluate()

    assert result["recall_at_5"] == 1.0
    assert result["mean_reciprocal_rank"] == 1.0
    assert result["unsupported_query_abstention_accuracy"] == 1.0
