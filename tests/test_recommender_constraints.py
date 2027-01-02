"""Offline regression tests for ModelMetadata and RankifyRecommender constraints."""

import pytest

from rankify.agent.model_registry import (
    Accuracy,
    ModelMetadata,
    Speed,
    filter_models,
)
from rankify.agent.recommender import RankifyRecommender


def _make_model(speed, memory_mb=100, gpu_required=False, api_required=False):
    return ModelMetadata(
        name="test-model",
        method="test",
        description="test model",
        speed=speed,
        accuracy=Accuracy.GOOD,
        gpu_required=gpu_required,
        memory_mb=memory_mb,
        best_for=["qa", "search"],
        api_required=api_required,
    )


@pytest.mark.parametrize(
    ("model_speed", "max_speed", "expected"),
    [
        (Speed.VERY_FAST, Speed.VERY_FAST, True),
        (Speed.FAST, Speed.VERY_FAST, False),
        (Speed.MEDIUM, Speed.FAST, False),
        (Speed.FAST, Speed.FAST, True),
        (Speed.SLOW, Speed.MEDIUM, False),
        (Speed.VERY_SLOW, Speed.SLOW, False),
        (Speed.VERY_SLOW, Speed.VERY_SLOW, True),
    ],
)
def test_matches_constraints_enforces_max_speed(model_speed, max_speed, expected):
    model = _make_model(speed=model_speed)
    assert model.matches_constraints({"max_speed": max_speed}) is expected


def test_matches_constraints_enforces_zero_max_memory_mb():
    model = _make_model(speed=Speed.VERY_FAST, memory_mb=50)
    zero_mem = _make_model(speed=Speed.VERY_FAST, memory_mb=0)

    assert model.matches_constraints({"max_memory_mb": 0}) is False
    assert zero_mem.matches_constraints({"max_memory_mb": 0}) is True


def test_recommend_for_latency_filters_both_primary_and_alternatives():
    recommender = RankifyRecommender()
    result = recommender.recommend_for_latency(max_latency_ms=10, task="search", include_reranker=True)

    assert result.retriever is not None
    assert result.retriever.speed == Speed.VERY_FAST
    for alt in result.alternatives["retrievers"]:
        assert alt.speed == Speed.VERY_FAST

    assert result.reranker is not None
    assert result.reranker.speed == Speed.VERY_FAST
    for alt in result.alternatives["rerankers"]:
        assert alt.speed == Speed.VERY_FAST


def test_filter_models_respects_max_speed():
    fast_rerankers = filter_models("reranker", {"max_speed": Speed.FAST})
    assert fast_rerankers
    assert all(m.speed in (Speed.VERY_FAST, Speed.FAST) for m in fast_rerankers)


def test_recommend_for_production_api_allowed_true_includes_local_models():
    recommender = RankifyRecommender()
    result = recommender.recommend_for_production(gpu_available=False, api_allowed=True)

    all_retrievers = [result.retriever, *result.alternatives["retrievers"]]
    all_rerankers = [result.reranker, *result.alternatives["rerankers"]]

    assert any(not m.api_required for m in all_retrievers)
    assert any(not m.api_required for m in all_rerankers)


def test_recommend_for_production_api_allowed_false_excludes_api_models():
    recommender = RankifyRecommender()
    result = recommender.recommend_for_production(gpu_available=False, api_allowed=False)

    all_retrievers = [result.retriever, *result.alternatives["retrievers"]]
    all_rerankers = [result.reranker, *result.alternatives["rerankers"]]

    assert all_retrievers and all(not m.api_required for m in all_retrievers)
    assert all_rerankers and all(not m.api_required for m in all_rerankers)
