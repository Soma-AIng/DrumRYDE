# DrumRYDE

**Drum transcription with Real and sYnthetic DEgradations**

Official repository of *DrumRYDE: Benchmarking and Improving Robustness of Automatic Drum Transcription to Audio Degradations*.

![Task](https://img.shields.io/badge/task-drum%20transcription-108694?style=flat-square&labelColor=1F1F1F)
![Degradations](https://img.shields.io/badge/degradations-11%20types-719470?style=flat-square&labelColor=1F1F1F)
![Items](https://img.shields.io/badge/evaluation%20items-4%2C633-9C6F41?style=flat-square&labelColor=1F1F1F)
![Paper](https://img.shields.io/badge/paper-under%20review-C4858D?style=flat-square&labelColor=1F1F1F)

[Introduction](#introduction) · [Quick start](#quick-start) · [Taxonomy](#degradation-taxonomy) · [Data format](#data-format) · [Evaluation](#evaluating-your-model) · [Citation](#citation)

## Introduction

Automatic drum transcription (ADT) models are mainly trained and evaluated under controlled recording conditions, whereas everyday recordings contain noise, reverberation, and other degradations. **DrumRYDE** evaluates a model on clean recordings, on real recordings, and on synthetically degraded versions of both.

- **Four evaluation groups.** *Clean*: 51 tracks from ENST-Drums, MDB Drums, and STAR-Drums. *Real*: 14 MMIP camera takes and 95 AudioSet clips. *Synthetic-Clean* and *Synthetic-Real*: the same recordings with added degradations.
- **11 degradation types in four categories.** Musical context, additive, convolutive, and nonlinear degradations at fixed severity levels, plus one composite smartphone-recording condition.
- **Human annotations for AudioSet.** 95 test clips from 73 YouTube channels are annotated by hand, and 18 of them are annotated a second time by a different annotator.
- **Channel-disjoint AudioSet splits.** 4,138 training, 520 validation, and 500 test clips of drum performances, with pseudo-labels for the training and validation clips.
- **Deterministic rendering.** Every degraded item is defined by a seed and a grid, so the audio is rendered locally from your own copy of the source recordings.
- **Fixed scoring.** The scorer checks the predictions against the fixed item list and writes no score when an item is missing.

This repository contains splits, annotations, metadata, and code. It does not contain audio.

## Repository structure

```text
DrumRYDE/
├── configs/
│   ├── main.yaml               # main grid: 29 type-level combinations + 1 composite condition
│   └── extended.yaml           # wider severity ranges
├── splits/
│   ├── clean_eval.tsv          # 51 clean evaluation tracks
│   ├── mmip_eval.tsv           # 14 MMIP takes and their time shifts
│   ├── audioset_eval.tsv       # 95 annotated AudioSet test clips
│   ├── audioset_excluded.tsv   # 5 sampled clips that are not evaluated, with the reason
│   └── audioset_{train,val,test}.jsonl
├── annotations/
│   ├── audioset_main/          # human annotations of the 95 clips (evaluation references)
│   ├── audioset_check/         # second annotations of 18 clips
│   ├── audioset_pseudo/        # pseudo-labels of the training and validation clips
│   └── README.md               # file format
├── metadata/
│   ├── items.jsonl             # one line = one evaluation item (7,642 lines)
│   ├── observed_degradation.jsonl  # 5,172 source recordings across splits
│   └── SCHEMA.md
├── drumryde/
│   ├── generate.py             # rendering
│   ├── degrade.py              # degradation units
│   ├── score.py                # official scoring
│   ├── ranges.py               # severity ranges (within, near, far)
│   ├── datasets.py             # source readers
│   └── labelmap.json           # source labels -> five classes
├── lists/                      # evaluation noise, speech, and impulse-response files, checksums
├── scripts/                    # preparation of MMIP, OpenAIR, and the MDB Drums accompaniment
└── tests/
```

## Quick start

```bash
git clone https://github.com/Soma-AIng/DrumRYDE.git
cd DrumRYDE
pip install -r requirements.txt

python -m drumryde.generate --config configs/main.yaml --out <rendered_dir>
python -m drumryde.score --audio <rendered_dir> --pred <prediction_dir> --out <result_dir>
```

Before rendering, set the paths of the [source recordings](#evaluation-data) in `configs/main.yaml`. Before scoring, write the [predictions](#evaluating-your-model) of your model for the rendered files. ffmpeg with libmp3lame is required, and all commands run from the repository root.

## Evaluation data

| Dataset | Name in this repository | Recordings | Domain | Reference |
|---|---|---:|---|---|
| ENST-Drums | `enst` | 21 minus-one tracks of drummer 3 | Clean | Released annotation |
| MDB Drums | `mdb` | 7 tracks | Clean | Released annotation |
| STAR-Drums | `star_test` | 23 tracks of the test split | Clean | Released annotation |
| AudioSet | `audioset` | 95 test clips from 73 channels | Real | Human annotation (this repository) |
| MMIP | `mmip_cam1` | 14 takes, camera 1 audio | Real | MIDI of the electronic kit |

- Eight tracks of the STAR-Drums test split are excluded because their songs are also in the MDB Drums tracks used for training and validation in the paper.
- All references are mapped to five classes: bass drum (`BD`), snare drum (`SD`), tom (`TT`), hi-hat (`HH`), and cymbal (`CY`).
- One evaluation item is one recording under one condition. The main grid has 1,581 items from clean recordings (51 × 31) and 3,052 from real recordings (109 × 28).

<details>
<summary><b>Source recordings</b>: where each source comes from and how it is prepared</summary>

| Source | Preparation |
|---|---|
| ENST-Drums | Use the public release as is (`drummer_3/`). |
| MDB Drums | `python scripts/mdb_accompaniment.py --mdb "<MDB Drums>" --out <dir>` builds the accompaniment from the MedleyDB stems. |
| STAR-Drums | Use the released `data/test/` folder as is. |
| MMIP | `python scripts/prepare_mmip.py --midi <dir> --video <dir> --out <dir>` extracts the camera 1 audio and writes the references on its time axis. |
| AudioSet | Save each clip of `splits/audioset_eval.tsv` as `<root>/wav/<clip_id>.wav`. A clip ID is `<YouTube ID>_<start in seconds>`; start and end times are in `splits/audioset_test.jsonl`. |
| MUSAN | Use the release as is. The evaluation files are listed in `lists/musan_eval.txt` and `lists/speech_eval.txt`. |
| OpenAIR | Download the three files named in `scripts/prepare_openair.py`, then run it. |
| Device response | `IR_GoogleNexusOneFrontMic.wav` from the Audio Degradation Toolbox. |

Set the dataset and pool roots in `configs/main.yaml`. Leave the seed, the pools, and the grid unchanged.

</details>

<details>
<summary><b>AudioSet clips</b>: selection, splits, and annotation</summary>

- `splits/audioset_{train,val,test}.jsonl` list 10-second AudioSet clips of drum performances with the YouTube ID, the segment, the AudioSet labels, and two selection scores. The Audio Spectrogram Transformer (AST) scores drum-kit presence in the audio, and a video classifier scores drumming activity.
- All clips of one YouTube channel are in the same split. The `channel` field is an anonymized channel index.
- Of 100 randomly sampled test clips, two were removed in an initial screening, two could not be annotated reliably, and one was used in a preliminary comparison. The remaining 95 clips are the evaluation set (`splits/audioset_eval.tsv`).
- Each clip was annotated by one of three annotators (`A1`, `A2`, `A3`). Regions where hits could not be counted are marked as uncertain and excluded from scoring.
- The pseudo-labels in `annotations/audioset_pseudo/` are the outputs of the released ADTOF model for the training and validation clips.

</details>

## Degradation taxonomy

Each degradation is applied alone at a fixed level. Accompaniment needs separate stems and is applied to the clean recordings only.

| Category | Degradation | Condition name | Parameter | Levels in the main grid |
|---|---|---|---|---|
| Musical context | Accompaniment | `dar` | Drum-to-accompaniment ratio (dB) | 6, 0, −6 |
| Additive, *y = x + n* | White noise | `white` | SNR (dB) | 24, 12, 6 |
| | Pink noise | `pink` | SNR (dB) | 24, 12, 6 |
| | Environmental sound | `musan` | SNR (dB) | 24, 12, 6 |
| | Interfering speech | `babblek` | SNR (dB) | 24, 12, 6 |
| Convolutive, *y = h \* x* | Reverberation | `rir` | RT60 (s) | 0.20, 1.79, 10.47 |
| | Low-pass | `lp` | Cutoff (kHz) | 8, 4 |
| | High-pass | `hp` | Stop-band edge (Hz) | 200 |
| Nonlinear | Clipping | `clip` | Clipped samples (%) | 1, 3, 10 |
| | Dynamic range compression | `drc` | Ratio | 2:1, 10:1 |
| | Lossy codec (MP3) | `mp3` | Bit rate (kb/s) | 128, 64, 32 |
| Composite | Smartphone recording | `chain_smartphone` | | device response → compression → clipping → pink noise |

`configs/extended.yaml` extends every type to more severe levels, for example SNRs down to −30 dB and MP3 at 8 kb/s. `drumryde/ranges.py` labels each level as `within`, `near`, or `far` relative to the augmentation ranges used in the paper.

<details>
<summary><b>Rendering rules</b></summary>

- **Base signal.** The full mix with accompaniment, mono, 44.1 kHz. Output files are 24-bit FLAC.
- **Determinism.** The random values of an item depend only on the seed, the dataset, the item, the condition, and the level. They do not depend on the model, the rendering order, or the other levels in the grid.
- **Time alignment.** The delays of compression and MP3 encoding are compensated, so the references stay valid.
- **Full scale.** If a result exceeds full scale, one common gain is applied to the whole waveform.
- **Platform.** Rendering on another platform reproduces the same parameters. The waveforms can differ in the last bits, and MP3 items depend on the ffmpeg and LAME build.
- **Held-out materials.** The noise, speech, and impulse-response files in `lists/` are used for evaluation only.

</details>

## Data format

[Observed degradation](metadata/observed_degradation.jsonl) provides optional estimates of accompaniment,
additive events and effective bandwidth for all 5,158 AudioSet clips and 14 MMIP camera 1 takes.
Join on `(dataset, item)`. See [methods and limitations](metadata/SCHEMA.md#observed-degradation).
For bandwidth only, two clips with a silent channel use a [mono average](metadata/SCHEMA.md#effective-bandwidth).

### `metadata/items.jsonl`

One line per evaluation item. An example:

```json
{
  "id": "enst/126_minus-one_salsa_sticks/white_24",
  "dataset": "enst",
  "item": "126_minus-one_salsa_sticks",
  "source_domain": "clean",
  "degradation": {"type": "white_noise", "category": "additive", "condition": "white_24", "value": 24.0, "unit": "dB SNR"},
  "base_id": "enst/126_minus-one_salsa_sticks/clean",
  "range": "within",
  "grid": "main",
  "audio": "enst/126_minus-one_salsa_sticks/white_24.flac"
}
```

The four evaluation groups follow from two fields:

| `source_domain` | `degradation` | Group | Items in the main grid |
|---|---|---|---:|
| `clean` | `null` | Clean | 51 |
| `real` | `null` | Real | 109 |
| `clean` | not `null` | Synthetic-Clean | 1,530 |
| `real` | not `null` | Synthetic-Real | 2,943 |

Field definitions are in [`metadata/SCHEMA.md`](metadata/SCHEMA.md).

```python
import json

items = [json.loads(line) for line in open("metadata/items.jsonl", encoding="utf-8")]
main = [it for it in items if it["grid"] == "main"]
reverb = [it for it in main if it["degradation"] and it["degradation"]["type"] == "reverberation"]
print(len(items), len(main), len(reverb))        # 7642 4633 480
```

### `annotations/audioset_main/<clip_id>.tsv`

```text
# drumryde_annotation	1
# clip	QbATwkJeuHg_20
# annotator	A2
# role	main
# duration	10.000
# full_listen	yes
# note	
1.234	BD
1.234	HH
2.000	SD	SS
U	3.500	4.200
```

A line is one hit (`seconds<TAB>class`, with an optional mark) or one uncertain region (`U<TAB>start<TAB>end`). The full format is in [`annotations/README.md`](annotations/README.md).

## Evaluating your model

1. Render the audio ([Quick start](#quick-start)).
2. For every rendered file, write one prediction file `<prediction_dir>/<dataset>/<item>/<condition>_<level>.txt` with the same name as the audio file. Each line is `seconds<TAB>class`, with the class in `BD`, `SD`, `TT`, `HH`, `CY`. Write an empty file when there is no onset.
3. Run `python -m drumryde.score`.

**Scoring rules.**

- The items to score are fixed by `splits/` and the grid. If a reference or a prediction is missing, no score is written.
- Onsets are matched per class with `mir_eval` using a 50-ms tolerance.
- For AudioSet, references and predictions inside the uncertain regions are removed before matching.
- The F1-score of a dataset under a condition is the micro F1-score over its items and classes.

**Outputs.**

| File | Content |
|---|---|
| `summary.csv` | Scores per dataset, the mean over the clean datasets, and the mean over the real datasets |
| `results.csv` | F1-score of every dataset and condition, with the counts and the per-class F1-scores |
| `per_item.csv` | True positives, false positives, and false negatives of every item and class |

| Column of `summary.csv` | Definition |
|---|---|
| `clean` | F1-score without added degradation |
| `synthetic` | Mean over the levels of each type within the augmentation ranges of the paper, then over the ten additive, convolutive, and nonlinear types |
| `near`, `far` | The same over the levels beyond those ranges, for the nine types with at least two such levels. Extended grid only. |

To score the extended grid on the clean datasets, as in the paper:

```bash
python -m drumryde.generate --config configs/extended.yaml --out <extended_dir> --datasets enst mdb star_test
python -m drumryde.score --config configs/extended.yaml --audio <extended_dir> --pred <prediction_dir> --out <result_dir> --datasets enst mdb star_test
```

### Reference scores

F1-scores (%) of released checkpoints without fine-tuning, computed with this scorer.

| Model | Clean | Real | Synthetic-Clean | Synthetic-Real |
|---|---:|---:|---:|---:|
| DT-Ensemble | 77.3 | 46.1 | 64.3 | 37.1 |
| OaF Drums | 55.3 | 36.4 | 44.2 | 28.5 |
| ADTOF | 80.4 | 58.8 | 68.1 | 46.1 |
| YourMT3+ (PS) | 72.5 | 46.5 | 60.9 | 36.7 |
| YourMT3+ (noPS) | 62.0 | 27.5 | 44.9 | 18.9 |

Clean and Synthetic-Clean are means over the three clean datasets; Real and Synthetic-Real are means over AudioSet and MMIP.

## License

DrumRYDE software is distributed under GPL-3.0-only. Our human annotation contributions, split assignments and evaluation design are available under CC BY 4.0. See [licensing scope](LICENSE.md) and [third-party notices](THIRD_PARTY.md) for exclusions and source terms.

## Citation

The paper is under review. Its citation will be added here.

Please also cite the sources of the recordings and materials you use:

```bibtex
@inproceedings{gillet2006enst,
  author    = {Gillet, Olivier and Richard, Ga{\"e}l},
  title     = {{ENST-Drums}: An Extensive Audio-Visual Database for Drum Signals Processing},
  booktitle = {Proc. 7th Int. Conf. Music Inf. Retrieval ({ISMIR})},
  address   = {Victoria, Canada},
  month     = oct,
  year      = {2006},
  doi       = {10.5281/zenodo.1415902}
}

@inproceedings{southall2017mdb,
  author    = {Southall, Carl and Wu, Chih-Wei and Lerch, Alexander and Hockman, Jason},
  title     = {{MDB} {D}rums: An Annotated Subset of {MedleyDB} for Automatic Drum Transcription},
  booktitle = {Late-Breaking Demo Session 18th Int. Soc. Music Inf. Retrieval Conf. ({ISMIR})},
  address   = {Suzhou, China},
  month     = oct,
  year      = {2017}
}

@article{weber2025star,
  author  = {Weber, Philipp and Uhle, Christian and M{\"u}ller, Meinard and Lang, Matthias},
  title   = {{STAR} {D}rums: A Dataset for Automatic Drum Transcription},
  journal = {Trans. Int. Soc. Music Inf. Retrieval},
  volume  = {8},
  number  = {1},
  pages   = {248--264},
  year    = {2025},
  doi     = {10.5334/tismir.244}
}

@article{kyriakou2025mmip,
  author  = {Kyriakou, T. and Aristidou, A. and Charalambous, P.},
  title   = {Multi-Modal Instrument Performances ({MMIP}): A Musical Database},
  journal = {Comput. Graph. Forum},
  volume  = {44}, number = {2}, pages = {e70025}, year = {2025},
  doi     = {10.1111/cgf.70025}
}

@inproceedings{gemmeke2017audio,
  author    = {Gemmeke, Jort F. and Ellis, Daniel P. W. and Freedman, Dylan and Jansen, Aren and Lawrence, Wade and Moore, R. Channing and Plakal, Manoj and Ritter, Marvin},
  title     = {Audio {S}et: An Ontology and Human-Labeled Dataset for Audio Events},
  booktitle = {Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. ({ICASSP})},
  pages     = {776--780},
  month     = mar,
  year      = {2017},
  doi       = {10.1109/ICASSP.2017.7952261}
}

@inproceedings{gong2021ast,
  author    = {Gong, Yuan and Chung, Yu-An and Glass, James},
  title     = {{AST}: Audio Spectrogram Transformer},
  booktitle = {Proc. Interspeech},
  pages     = {571--575},
  year      = {2021},
  doi       = {10.21437/Interspeech.2021-698}
}

@article{zehren2023high,
  author  = {Zehren, Micka{\"e}l and Alunno, Marco and Bientinesi, Paolo},
  title   = {High-Quality and Reproducible Automatic Drum Transcription from Crowdsourced Data},
  journal = {Signals},
  volume  = {4},
  number  = {4},
  pages   = {768--787},
  year    = {2023},
  doi     = {10.3390/signals4040042}
}

@misc{snyder2015musan,
  author        = {Snyder, David and Chen, Guoguo and Povey, Daniel},
  title         = {{MUSAN}: A Music, Speech, and Noise Corpus},
  howpublished  = {arXiv:1510.08484},
  year          = {2015},
  eprint        = {1510.08484},
  archivePrefix = {arXiv}
}

@inproceedings{mauch2013audio,
  author    = {Mauch, Matthias and Ewert, Sebastian},
  title     = {The {Audio Degradation Toolbox} and Its Application to Robustness Evaluation},
  booktitle = {Proc. 14th Int. Soc. Music Inf. Retrieval Conf. ({ISMIR})},
  address   = {Curitiba, Brazil},
  pages     = {83--88},
  month     = nov,
  year      = {2013}
}
```

| Entry | Source |
|---|---|
| `gillet2006enst` | ENST-Drums |
| `southall2017mdb` | MDB Drums |
| `weber2025star` | STAR-Drums |
| `kyriakou2025mmip` | MMIP |
| `gemmeke2017audio` | AudioSet |
| `gong2021ast` | [Audio Spectrogram Transformer (AST)](https://www.isca-archive.org/interspeech_2021/gong21b_interspeech.html) for AudioSet clip selection, accompaniment detection and additive event detection |
| `zehren2023high` | ADTOF, the model behind the pseudo-labels |
| `snyder2015musan` | MUSAN |
| `mauch2013audio` | Audio Degradation Toolbox, the device response and the composite chain |
