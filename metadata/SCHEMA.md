# Item metadata

`items.jsonl` has one JSON record per evaluation item: one recording under one condition. It is written by
`scripts/build_metadata.py` from `splits/` and `configs/`.

| Field | Value |
|---|---|
| `id` | `<dataset>/<item>/<condition>` |
| `dataset` | `enst`, `mdb`, `star_test`, `audioset`, or `mmip_cam1` |
| `item` | Track, clip, or take name, as in `splits/` |
| `source_domain` | `clean` or `real`: the recording before any added degradation |
| `degradation` | `null` for the recording itself; otherwise the added degradation (below) |
| `base_id` | `id` of the recording without added degradation; `null` for that recording |
| `range` | `within`, `near`, or `far` relative to the augmentation ranges of the paper; `null` for the recording itself, accompaniment, and the composite condition |
| `grid` | `main`, or `extended` for the items that only the extended grid adds |
| `audio` | Path of the rendered file under the output directory |
| `channel` | AudioSet only: anonymized YouTube channel of the clip |

`degradation`:

| Field | Value |
|---|---|
| `type` | `accompaniment`, `white_noise`, `pink_noise`, `environmental_sound`, `interfering_speech`, `reverberation`, `low_pass`, `high_pass`, `clipping`, `dynamic_range_compression`, `lossy_codec_mp3`, or `composite` |
| `category` | `musical_context`, `additive`, `convolutive`, `nonlinear`, or `composite` |
| `condition` | Condition name used in file names, e.g. `lp_8000` |
| `value`, `unit` | Level as reported in the paper, e.g. `4000.0`, `Hz cutoff` for `lp_8000` |

The four evaluation groups follow from two fields:

| `source_domain` | `degradation` | Group |
|---|---|---|
| `clean` | `null` | Clean |
| `real` | `null` | Real |
| `clean` | not `null` | Synthetic-Clean |
| `real` | not `null` | Synthetic-Real |

## Splits

| File | Content |
|---|---|
| `splits/clean_eval.tsv` | The 51 clean evaluation tracks |
| `splits/mmip_eval.tsv` | The 14 MMIP takes with the time shifts applied to the MIDI annotations |
| `splits/audioset_{train,val,test}.jsonl` | AudioSet drum clips by split. All clips of a YouTube channel are in one split (`channel`). |
| `splits/audioset_eval.tsv` | The 95 annotated test clips: channel, annotator, and second annotator |
| `splits/audioset_excluded.tsv` | The 5 clips of the 100 sampled test clips that are not evaluated, with the reason |

Reasons in `audioset_excluded.tsv`: `screening` (removed in the initial screening), `not_annotatable` (could not be
annotated reliably), `preliminary_comparison` (used in a preliminary comparison before the evaluation).

## Observed degradation

[observed_degradation.jsonl](observed_degradation.jsonl) provides optional estimates for 5,172 original recordings
across all AudioSet splits and MMIP camera 1. The reported experiments did not use these estimates.
Join to [items.jsonl](items.jsonl) on `(dataset, item)` using the clip or take ID.
Synthetic-Real items share the observed degradation estimates of their corresponding Real recordings.
Applied degradations are recorded separately in `items.jsonl`.

| Field in `observed_degradation` | Type | Meaning |
|---|---|---|
| `musical_context` | boolean | Detected accompaniment or vocals |
| `additive` | boolean | Detected human, natural or noise events from the classes below |
| `low_pass_khz` | number or null | Effective bandwidth in kHz, or null if no frequency bin qualifies |

### AST estimates

[AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902) processes 16 kHz mono audio.
Use one window of up to 10 s per AudioSet clip and consecutive 10 s windows per MMIP take,
aligning the last window to the end if needed. Any window at or above threshold sets the flag.
Longer takes thus offer more opportunities for false positives.

We selected the following [AudioSet ontology](https://github.com/audioset/ontology) classes.

- `musical_context` (57) includes Musical instrument descendants except the Percussion and Bell
  subtrees, plus the Singing subtree and Humming.
- `additive` (84) includes Human sounds except the Singing subtree and Humming, all Natural sounds,
  Environmental noise, Static, Mains hum, White noise and Pink noise.

#### Calibration

We listened to 100 AudioSet clips sampled in split file order with Python
`random.Random(0).sample(train + val, 100)` (84 train, 16 validation). We labeled accompaniment
for `musical_context` and speech or other noise for `additive` (82 and 90 negatives, respectively).

For each target, score a window by taking the maximum of `(p - mean) / (sd + s0)` over its classes.
For each class, `p` is the AST sigmoid output. Its mean and population SD come from target-negative clips.
This puts classes on comparable scales. Adding the target’s median class SD (`s0`) limits amplification
in low-variance classes, adapting the denominator from [Tibshirani et al. (2002)](https://pmc.ncbi.nlm.nih.gov/articles/PMC124443/).

Among midpoints of adjacent distinct scores, we chose the highest one maximizing balanced accuracy
on the same 100 clips. The [configuration](../configs/observed_ast.json) stores class indices, statistics and exact thresholds.

### Effective bandwidth

[URGENT](https://github.com/urgent-challenge/urgent2024_challenge/blob/main/utils/estimate_audio_bandwidth.py)
estimates the highest frequency above its −50 dB threshold over the full recording at the original
sample rate. This need not match a filter cutoff. Only the two stereo clips with one entirely silent
channel were averaged to mono for this estimate.

### Regenerating estimates

Use all original AudioSet WAVs and the 44.1 kHz mono MMIP camera 1 WAVs used for rendering.
We used an NVIDIA L4, Python 3.12.3, PyTorch and torchaudio 2.8.0+cu129, transformers 4.46.3,
NumPy 2.5.4, soundfile 0.14.0 and soxr 1.2.0 with the fixed calibration parameters.

```sh
python scripts/observed.py --audioset /path/to/wav44 --mmip /path/to/mmip_cam1/wav --cache /path/to/new-cache --batch 16 --workers 4
```
