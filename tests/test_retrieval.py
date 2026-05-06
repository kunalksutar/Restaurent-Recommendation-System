"""
Unit tests for retrieval/types.py and retrieval/fusion.py

Tests cover:
  - unwrap_chroma   — distance-to-similarity conversion, nested list flattening
  - RetrievalResult — NamedTuple field access
  - _minmax         — score normalisation edge cases
  - fuse_rank       — candidate merging and sorting (mocked retrieval calls)
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from retrieval.fusion import FusedResult, _minmax, fuse_rank
from retrieval.types import RetrievalResult, unwrap_chroma


# ── unwrap_chroma ─────────────────────────────────────────────────────────────

class TestUnwrapChroma:

    def test_flattens_nested_lists(self):
        raw = {
            'ids':       [['id1', 'id2']],
            'documents': [['doc1', 'doc2']],
            'metadatas': [[{'cuisine': 'Thai'}, {'cuisine': 'Italian'}]],
            'distances': [[0.2, 0.4]],
        }
        result = unwrap_chroma(raw)
        assert result.ids   == ['id1', 'id2']
        assert result.docs  == ['doc1', 'doc2']
        assert result.metas == [{'cuisine': 'Thai'}, {'cuisine': 'Italian'}]

    def test_converts_distances_to_similarities(self):
        raw = {'ids': [['x']], 'documents': [['']], 'metadatas': [[{}]], 'distances': [[0.3]]}
        result = unwrap_chroma(raw)
        assert abs(result.scores[0] - 0.7) < 1e-6  # 1.0 - 0.3

    def test_handles_missing_keys_with_empty_defaults(self):
        result = unwrap_chroma({})
        assert result.ids   == []
        assert result.docs  == []
        assert result.metas == []
        assert result.scores == []

    def test_returns_retrieval_result_type(self):
        raw = {'ids': [[]], 'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
        result = unwrap_chroma(raw)
        assert isinstance(result, RetrievalResult)


# ── _minmax ───────────────────────────────────────────────────────────────────

class TestMinmax:

    def test_normalises_to_zero_one(self):
        normed = _minmax([0.0, 0.5, 1.0])
        assert abs(normed[0] - 0.0) < 1e-6
        assert abs(normed[1] - 0.5) < 1e-6
        assert abs(normed[2] - 1.0) < 1e-6

    def test_all_equal_returns_ones(self):
        normed = _minmax([0.4, 0.4, 0.4])
        assert all(v == 1.0 for v in normed)

    def test_empty_returns_empty(self):
        assert _minmax([]) == []

    def test_single_element_returns_one(self):
        # With a single value lo == hi → returns ones
        normed = _minmax([0.7])
        assert normed == [1.0]


# ── fuse_rank ─────────────────────────────────────────────────────────────────

class TestFuseRank:

    def _make_result(self, ids, scores):
        """Helper: build a RetrievalResult with minimal stub data."""
        docs  = ['doc'] * len(ids)
        metas = [{'cuisine': 'Test', 'location': 'City', 'doc_id': i} for i in ids]
        return RetrievalResult(ids=ids, docs=docs, metas=metas, scores=scores)

    @patch('retrieval.fusion.retrieve_images_by_text')
    @patch('retrieval.fusion.retrieve_articles')
    def test_returns_top_n_results(self, mock_text, mock_img):
        mock_text.return_value = self._make_result(['t1', 't2', 't3'], [0.9, 0.7, 0.5])
        mock_img.return_value  = self._make_result(['i1', 'i2'],       [0.8, 0.6])

        rows = fuse_rank('test query', k_text=3, k_img=2, top_n=3)
        assert len(rows) == 3

    @patch('retrieval.fusion.retrieve_images_by_text')
    @patch('retrieval.fusion.retrieve_articles')
    def test_sorted_descending_by_fused_score(self, mock_text, mock_img):
        mock_text.return_value = self._make_result(['t1'], [0.9])
        mock_img.return_value  = self._make_result(['i1'], [0.5])

        rows = fuse_rank('query', w_text=0.6, w_img=0.4, top_n=5)
        scores = [r.fused for r in rows]
        assert scores == sorted(scores, reverse=True)

    @patch('retrieval.fusion.retrieve_images_by_text')
    @patch('retrieval.fusion.retrieve_articles')
    def test_modality_labels_correct(self, mock_text, mock_img):
        mock_text.return_value = self._make_result(['t1'], [0.9])
        mock_img.return_value  = self._make_result(['i1'], [0.8])

        rows = fuse_rank('query', top_n=10)
        modalities = {r.modality for r in rows}
        assert modalities == {'article', 'image'}

    @patch('retrieval.fusion.retrieve_images_by_text')
    @patch('retrieval.fusion.retrieve_articles')
    def test_empty_results_handled_gracefully(self, mock_text, mock_img):
        mock_text.return_value = self._make_result([], [])
        mock_img.return_value  = self._make_result([], [])

        rows = fuse_rank('query', top_n=5)
        assert rows == []

    @patch('retrieval.fusion.retrieve_images_by_text')
    @patch('retrieval.fusion.retrieve_articles')
    def test_weight_tuning_changes_ranking(self, mock_text, mock_img):
        """Text-heavy weighting should rank the article candidate first."""
        mock_text.return_value = self._make_result(['t1'], [0.9])
        mock_img.return_value  = self._make_result(['i1'], [0.95])

        text_heavy = fuse_rank('q', w_text=0.9, w_img=0.1, top_n=2)
        img_heavy  = fuse_rank('q', w_text=0.1, w_img=0.9, top_n=2)

        assert text_heavy[0].modality == 'article'
        assert img_heavy[0].modality  == 'image'
