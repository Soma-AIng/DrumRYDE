# DrumRYDE provenance and third-party terms

## Software

**Powered by the Audio Degradation Toolbox, Queen Mary, University of London**.

Parts of `drumryde/degrade.py` are Python adaptations of the Audio Degradation Toolbox by Matthias Mauch and Sebastian Ewert. Original notice for the filter, clipping and compression units follows.

> This file copyright 2013 Sebastian Ewert, Matthias Mauch and QMUL.

The upstream [INFO](https://github.com/hagenw/audio-degradation-toolbox/blob/6f06bcc4ad9c4234f4a9ec655814889ba712c8e7/INFO) and [MATLAB units](https://github.com/hagenw/audio-degradation-toolbox/tree/6f06bcc4ad9c4234f4a9ec655814889ba712c8e7/AudioDegradationToolbox/degradationUnits) specify GPL-2.0-or-later. DrumRYDE uses the GPLv3 option for the combined program. Changes in the 2026-12-23 release include Python implementations of high-pass filtering, percentile clipping and equal-attack/release compression with delay compensation. The toolbox also informed normalization and device response processing. Its microphone impulse response is obtained separately.

The bandwidth estimator in `scripts/observed.py` adapts the [URGENT 2024 Challenge implementation](https://github.com/urgent-challenge/urgent2024_challenge/blob/9f16cef8aed4effc948c22f53598648074ac1d63/utils/estimate_audio_bandwidth.py) under [Apache-2.0](LICENSES/Apache-2.0.txt). The 2026-12-23 adaptation accepts an array, vectorizes bin selection, returns kHz and handles a silent stereo channel before estimation. These revision links identify reference copies used for comparison.

## Data in the repository

- [AudioSet](https://research.google.com/audioset/download.html), Google Inc., [CC BY 4.0](LICENSES/CC-BY-4.0.txt). We selected drum performances, reformatted clip identifiers, time intervals and labels, assigned channel-disjoint splits, and added scores and pseudonymous channel indices. The license for the metadata grants no rights to third-party videos. The [AudioSet ontology](https://github.com/audioset/ontology) is separately licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Its hierarchy informed class selection.
- The team corrected model drafts to produce the human annotations for 95 clips and collected second annotations for 18. The license for our contributions covers only rights we hold.
- `annotations/audioset_pseudo/` contains [ADTOF](https://github.com/MZehren/ADTOF) predictions. The selection scores and observed estimates use tools including [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593), [VideoMAE](https://github.com/MCG-NJU/VideoMAE) and the bandwidth estimator. These outputs are outside the explicit team data grant. A model license alone does not establish the licensing status of every prediction. No model weights are supplied.

## Materials obtained separately

Obtain the version you are authorized to use. Check its terms before sharing any rendered audio. The repository supplies file references, preparation instructions and evaluation conditions. It does not distribute the recordings, stems, original MIDI files or impulse responses.

| Source | Terms and scope |
|---|---|
| [ENST-Drums](https://zenodo.org/records/7432188) | The Zenodo record specifies research use and CC BY-NC-ND 4.0. Do not distribute adapted audio under that license. Check any separate agreement for earlier copies. |
| [MDB Drums](https://github.com/CarlSouthall/MDBDrums) and [MedleyDB](https://medleydb.weebly.com/downloads.html) | See the audio and annotation terms, including CC BY-NC-SA 4.0 and the MedleyDB conditions for stems. |
| [STAR Drums](https://zenodo.org/records/15690078) | Consult the asset licenses in the distribution, especially the MUSDB-derived material. The record-level license does not establish permission for every mix. |
| [MMIP](https://mmip.cs.ucy.ac.cy/License.html) | CC BY-NC-SA 4.0. Take identifiers and synchronization values are used here. |
| [MUSAN](https://www.openslr.org/17/) | OpenSLR lists CC BY 4.0. Preserve the original credits and consult the included provenance for individual recordings. |
| [OpenAIR](https://webfiles.york.ac.uk/OPENAIR/IRs/) | Check the credits and license for each of the three rooms listed in the preparation script. |
| [Audio Degradation Toolbox](https://github.com/hagenw/audio-degradation-toolbox) | Obtain the Nexus One microphone response separately and check accompanying terms. |

See the [citation list](README.md#citation) for research references.
