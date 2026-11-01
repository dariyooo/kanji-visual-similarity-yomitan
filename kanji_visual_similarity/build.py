"""Builds the visual similarity dictionary: the look-alikes of every kanji, computed with the DaKanji recognition CNN.

Each kanji's embedding blends the CNN's class weights with its head activations for the kanji rendered in three
fonts, the kanji with the most similar embeddings (cosine) are its look-alikes.
"""

import json
import unicodedata
import zipfile
from pathlib import Path

import torch
from char_recognition.engine.checkpoint import CheckpointManager
from char_recognition.export.loading import load_recognizer
from char_recognition.models.recognizer import CharRecognizer
from dalang_dict import GitHubFile, GitHubReleaseAsset, build_index, fetch, package_dictionary

from kanji_visual_similarity.embed import (
    aggregate_fonts,
    blend_embeddings,
    class_weight_embedding,
    extract_image_embeddings,
)
from kanji_visual_similarity.pair_evaluation import evaluate_pairs, load_lookalike_pairs
from kanji_visual_similarity.render import SIMILARITY_FONTS, extract_fonts, render_glyphs
from kanji_visual_similarity.similarity_search import top_k_similar

GITHUB_REPO = "dariyooo/kanji-visual-similarity-yomitan"
ASSET = "kanji-visual-similarity-yomitan"
TITLE = "DaKanji Visual Similarity"

CNN_REPO = "dariyooo/DaKanji-Single-Kanji-Recognition"
# Locked to a version in sources.lock.json, updated by the Update workflow
WEIGHTS = GitHubReleaseAsset(
    "char_classifier_weights.zip",
    repo=CNN_REPO,
    asset="char_classifier_weights.zip",
    used_for="CNN checkpoint: labels, class weights and head activations as kanji embeddings",
)
FONTS = GitHubFile(
    "fonts.zip",
    repo=CNN_REPO,
    path="fonts/fonts.zip",
    branch="master",
    used_for="Noto Serif CJK JP, Noto Sans CJK JP and Klee One to render the kanji",
)
# Curated look-alike pairs, the lowest score of a found pair is the cutoff for all look-alikes
LOOKALIKE_PAIRS = Path(__file__).parent / "lookalike_pairs.toml"

TMP_DIR = Path("tmp")
NEIGHBOURS = 10
BATCH_SIZE = 512

# Tag of the "similar" stat of every kanji entry: [name, category, order, notes, score]
TAG_BANK = [["similar", "misc", 0, "Visually similar kanji", 0]]

INDEX_FIELDS = {
    "sourceLanguage": "ja",
    "author": "CaptainDario (DaAppLab)",
    "url": f"https://github.com/{GITHUB_REPO}",
    "description": "Visually similar kanji (look-alikes), computed with the DaKanji recognition CNN. "
    "The similarity is purely visual and independent of shared components.",
    "attribution": f"DaKanji recognition CNN by CaptainDario (MIT), https://github.com/{CNN_REPO}. "
    "Fonts: Noto Serif/Sans CJK JP and Klee One (SIL OFL 1.1).",
}


def is_kanji(char: str) -> bool:
    return unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))


def load_model(weights_zip: Path, directory: Path) -> tuple[CharRecognizer, list[str]]:
    """Extracts the checkpoint and returns the model with the labels of its classes."""
    with zipfile.ZipFile(weights_zip) as archive:
        (name,) = archive.namelist()
        archive.extract(name, directory)
    checkpoint = directory / name
    model = load_recognizer(checkpoint)
    labels = CheckpointManager.load(checkpoint)["meta"]["labels"]
    if len(labels) != model.num_classes:
        raise ValueError(f"{len(labels)} labels but the model has {model.num_classes} classes")
    return model, labels


def embed(model: CharRecognizer, labels: list[str], fonts_dir: Path) -> torch.Tensor:
    """Class weights blended with the head activations averaged over the fonts, one row per label."""
    heads, masks = [], []
    for font_name, font_file in SIMILARITY_FONTS:
        glyphs, covered = render_glyphs(labels, fonts_dir / font_file, size=model.image_size)
        print(f"Font {font_name}: {int(covered.sum())}/{len(labels)} glyphs covered.")
        heads.append(extract_image_embeddings(model, glyphs, batch_size=BATCH_SIZE)["head"])
        masks.append(covered)
    head, _ = aggregate_fonts(heads, masks)
    # A label without any glyph has a zero head row and falls back to its class weights
    return blend_embeddings(head, class_weight_embedding(model))


def auto_cutoff(
    labels: list[str], pairs: dict[str, list[tuple[str, str]]], indices: torch.Tensor, scores: torch.Tensor
) -> float:
    """Lowest score at which a curated kanji look-alike pair was found, every neighbour above it is kept."""
    index = {c: i for i, c in enumerate(labels)}
    hit_scores = []
    for pair_list in pairs.values():
        for a, b in pair_list:
            if not (is_kanji(a) and is_kanji(b)):
                continue
            for query, target in ((index[a], index[b]), (index[b], index[a])):
                row = indices[query].tolist()
                if target in row:
                    hit_scores.append(float(scores[query][row.index(target)]))
    return min(hit_scores) if hit_scores else 0.0


def find_similar_kanji(
    labels: list[str], embedding: torch.Tensor, pairs: dict[str, list[tuple[str, str]]]
) -> dict[str, list[dict]]:
    """Up to `NEIGHBOURS` look-alikes per kanji, only kanji and only above the cutoff of the curated `pairs`."""
    kanji = torch.tensor([is_kanji(c) for c in labels])
    indices, scores = top_k_similar(embedding, k=NEIGHBOURS, valid=kanji)
    cutoff = auto_cutoff(labels, pairs, indices, scores)

    overall = evaluate_pairs(embedding, labels, pairs, k=NEIGHBOURS, valid=kanji)["overall"]
    print(f"Look-alike pairs: hit@{NEIGHBOURS} {overall.hit_rate:.2f}, MRR {overall.mrr:.3f}, cutoff {cutoff:.3f}.")

    similar = {}
    for i in range(len(labels)):
        if not kanji[i]:
            continue
        # Rounded and ordered by label on equal scores, so float noise across machines does not reorder them
        neighbours = [(round(s, 4), j) for j, s in zip(indices[i].tolist(), scores[i].tolist(), strict=True)]
        neighbours.sort(key=lambda n: (-n[0], n[1]))
        similar[labels[i]] = [{"char": labels[j], "score": s} for s, j in neighbours if s >= round(cutoff, 4)]
    return similar


def build_kanji_bank(similar: dict[str, list[dict]]) -> list[list]:
    """One entry per kanji with look-alikes: [kanji, onyomi, kunyomi, tags, meanings, stats]."""
    return [
        [char, "", "", "", [], {"similar": " ".join(n["char"] for n in neighbours)}]
        for char, neighbours in similar.items()
        if neighbours  # no real look-alikes, no entry
    ]


def main() -> None:
    model, labels = load_model(fetch(WEIGHTS), TMP_DIR / "weights")
    fonts_dir = TMP_DIR / "fonts"
    extract_fonts(fetch(FONTS), fonts_dir)

    similar = find_similar_kanji(labels, embed(model, labels, fonts_dir), load_lookalike_pairs(LOOKALIKE_PAIRS))
    (TMP_DIR / "similar_kanji.json").write_text(json.dumps(similar, ensure_ascii=False, indent=1), encoding="utf-8")

    index = build_index(TITLE, GITHUB_REPO, ASSET, **INDEX_FIELDS)
    package_dictionary(ASSET, index, {"kanji_bank": build_kanji_bank(similar), "tag_bank": TAG_BANK})
