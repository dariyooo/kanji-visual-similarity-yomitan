import pytest
import torch

from kanji_visual_similarity.build import INDEX_FIELDS, auto_cutoff, build_kanji_bank, find_similar_kanji, is_kanji


def test_index_has_required_fields():
    for field in ("sourceLanguage", "author", "url", "description", "attribution"):
        assert field in INDEX_FIELDS


def test_is_kanji():
    assert all(is_kanji(c) for c in "口囗曰日")
    assert not any(is_kanji(c) for c in "ロコあア々ー")


def test_auto_cutoff_ignores_pairs_with_kana():
    labels = ["口", "日", "ロ"]
    indices = torch.tensor([[2, 1], [0, 2], [0, 1]])
    scores = torch.tensor([[0.9, 0.7], [0.7, 0.5], [0.9, 0.5]])
    pairs = {"kanji": [("口", "日")], "kana": [("口", "ロ")]}
    assert auto_cutoff(labels, pairs, indices, scores) == pytest.approx(0.7)


def test_similar_kanji_contain_no_kana():
    labels = list("口日目田由甲申百白千干土ロコエ")  # more than NEIGHBOURS labels
    torch.manual_seed(0)
    similar = find_similar_kanji(labels, torch.randn(len(labels), 8), {"pairs": [("口", "日")]})
    assert set(similar) == set("口日目田由甲申百白千干土")
    assert all(is_kanji(n["char"]) for neighbours in similar.values() for n in neighbours)


def test_kanji_bank_skips_kanji_without_look_alikes():
    similar = {"口": [{"char": "囗", "score": 0.9}, {"char": "日", "score": 0.8}], "一": []}
    assert build_kanji_bank(similar) == [["口", "", "", "", [], {"similar": "囗 日"}]]
