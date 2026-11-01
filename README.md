# kanji-visual-similarity-yomitan

Visually similar kanji (look-alikes) for Yomitan and DaKanji, computed with the DaKanji recognition CNN.

Each kanji gets up to 10 look-alikes as a `similar` stat, e.g. `["口","","","",[],{"similar":"囗 曰 日 凵 匚 回 匸 冂 目 巨"}]`.
The similarity is purely visual and independent of shared components, it is meant to be installed alongside a kanji dictionary like KANJIDIC.

## Sources

The look-alikes are computed by the build, from the [DaKanji recognition CNN](https://github.com/dariyooo/DaKanji-Single-Kanji-Recognition):

* **CNN checkpoint** (`char_classifier_weights.zip` of the CNN's latest release): the model and its 6,507 labels.
* **Fonts** (`fonts/fonts.zip` of the CNN repo): Noto Serif CJK JP, Noto Sans CJK JP and Klee One.
* **Model code**: the CNN repo's `char_recognition` package, pinned to a commit in `pyproject.toml`.

How the look-alikes are derived (`kanji_visual_similarity/`):

1. Every label is rendered in the three fonts and run through the CNN, its head activations are averaged over the fonts.
2. They are blended with the class weights of the CNN's last layer into one embedding per label.
3. The 10 labels with the most similar embedding (cosine) are the look-alikes of a kanji.
   Only kanji are kept, the 152 kana are neither headwords nor look-alikes.
4. Look-alikes below the cutoff are dropped: the lowest score at which a curated look-alike pair
   (`kanji_visual_similarity/lookalike_pairs.toml`) is found, currently 0.564.
   Kanji without any look-alike above it get no entry.

The checkpoint and fonts are locked to a version in `sources.lock.json`.
The *Update* workflow checks them weekly, so a new CNN release is picked up automatically and released if the dictionary changed.

## Installation

Make sure [uv](https://github.com/astral-sh/uv) is installed on your system and run

``` bash
uv sync
```

## Usage

``` bash
uv run build.py
```

This creates the dictionary in `out/` (`kanji-visual-similarity-yomitan.zip`, `kanji-visual-similarity-yomitan.index.json` and `kanji-visual-similarity-yomitan.manifest.json`).
Downloaded sources are cached in `tmp/sources/`, the uncompressed dictionary is kept in `tmp/kanji-visual-similarity-yomitan/` for inspection.
`tmp/similar_kanji.json` lists the look-alikes of every kanji with their scores.
The build runs on the CPU in about half a minute, on Linux uv installs the CPU only torch.

## Development

``` bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pyright               # type check
uv run pytest                # tests
```

The repo follows the [DaLang dictionary repo standard](https://github.com/dariyooo/dalang-dict-utils/blob/main/docs/repo-standard.md),
update the shared setup with `uvx copier update --trust`.

## Release

Push a tag with today's date:

``` bash
git tag 2026-11-01 && git push origin 2026-11-01
```

The *Release* workflow runs the checks, builds the dictionary with the tag as revision and publishes it as the GitHub release of the tag.
To redo a release, push the tag again with `git tag -f 2026-11-01 && git push -f origin 2026-11-01`.
Installed dictionaries pick up new releases through "Check for updates".

## License

The look-alikes and the code in `kanji_visual_similarity/` come from the [DaKanji recognition CNN](https://github.com/dariyooo/DaKanji-Single-Kanji-Recognition) by CaptainDario (MIT).
The fonts (Noto Serif/Sans CJK JP, Klee One) are licensed under the SIL Open Font License 1.1, they are only used to render the kanji and not distributed.
