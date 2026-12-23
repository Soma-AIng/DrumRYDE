# SPDX-License-Identifier: GPL-3.0-only
# Includes an adaptation of URGENT 2024 estimate_audio_bandwidth.py (Apache-2.0).
# Modified by DrumRYDE contributors, 2026-12-23. Array input, vectorized
# bin selection, kHz output and silent-channel handling. See THIRD_PARTY.md.
"""Extract optional observed metadata from original real recordings."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'MIT/ast-finetuned-audioset-10-10-0.4593'
REV = 'f826b80d28226b62986cc218e5cec390b1096902'
PARAMS = json.loads((ROOT / 'configs/observed_ast.json').read_text())


def sources():
    rows = []
    for split in ('train', 'val', 'test'):
        path = ROOT / f'splits/audioset_{split}.jsonl'
        for line in path.read_text().splitlines():
            rows.append(('audioset', json.loads(line)['clip_id']))
    with (ROOT / 'splits/mmip_eval.tsv').open() as f:
        rows.extend(('mmip_cam1', r['take']) for r in csv.DictReader(f, delimiter='\t'))
    if len(rows) != len(set(rows)):
        raise ValueError('Duplicate source ID')
    return rows


def top_score(probs, cfg):
    return max(((probs[i] - mu) / (sd + cfg['s0']), i)
               for i, mu, sd in zip(cfg['ast_ids'], cfg['mean'], cfg['sd']))


def bandwidth(x, sr):
    """URGENT 2024 estimate_audio_bandwidth.py, original sample rate and channels."""
    import torch
    n = int(512 / 16000 * sr)
    spec = torch.stft(torch.from_numpy(x.T), n, hop_length=int(256 / 16000 * sr),
                      window=torch.hann_window(n), onesided=True, return_complex=True)
    p = (spec.real.square() + spec.imag.square()).mean(2)
    threshold = p.amax(dim=1).min() * 1e-5
    bins = (p.amin(dim=0) > threshold).nonzero()
    if not len(bins):
        return None
    return round(torch.fft.rfftfreq(n, d=1 / sr)[bins[-1, 0]].item() / 1000, 3)


def segments(length, sr, dataset):
    width = 10 * sr
    starts = [0]
    if dataset == 'mmip_cam1' and length > width:
        starts = list(range(0, length - width + 1, width))
        if starts[-1] + width < length:
            starts.append(length - width)
    return [slice(s, min(length, s + width)) for s in starts]


def bandwidth_input(audio):
    """Downmix only stereo recordings with exactly one entirely silent channel."""
    if audio.shape[1] == 2 and audio.any(axis=0).sum() == 1:
        return audio.mean(axis=1, keepdims=True)
    return audio


def read_source(job):
    import soundfile as sf
    import soxr
    dataset, item, path = job
    audio, sr = sf.read(path, always_2d=True, dtype='float64')
    if len(audio) < sr // 10:
        raise ValueError(f'Too short: {path}')
    khz = bandwidth(bandwidth_input(audio), sr)
    clips = [soxr.resample(audio[w].astype('float32').mean(1), sr, 16000)[:160000]
             for w in segments(len(audio), sr, dataset)]
    return dataset, item, khz, clips


def extract(jobs, args):
    import torch
    import torchaudio  # ASTFeatureExtractor uses Kaldi fbank
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'{device}, torch {torch.__version__}, torchaudio {torchaudio.__version__}', flush=True)
    fe = ASTFeatureExtractor.from_pretrained(args.model, revision=REV)
    model = ASTForAudioClassification.from_pretrained(args.model, revision=REV).eval().to(device)
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool, torch.inference_mode():
        # Keep the number of prefetched waveforms bounded, even on slow CPUs.
        for start in range(0, len(jobs), args.batch):
            records = list(pool.map(read_source, jobs[start:start + args.batch]))
            signals = [clip for *_, clips in records for clip in clips]
            predictions = []
            for i in range(0, len(signals), args.batch):
                batch = fe(signals[i:i + args.batch], sampling_rate=16000, return_tensors='pt')
                predictions.extend(model(**batch.to(device)).logits.sigmoid().cpu().tolist())
            outputs = iter(predictions)
            for dataset, item, khz, clips in records:
                scores = {key: [] for key in PARAMS}
                top_ids = {key: [] for key in PARAMS}
                for _ in clips:
                    probs = next(outputs)
                    if len(probs) != 527 or not all(math.isfinite(p) for p in probs):
                        raise ValueError(f'Invalid AST output for {item}')
                    for key, cfg in PARAMS.items():
                        value, idx = top_score(probs, cfg)
                        scores[key].append(value)
                        top_ids[key].append(idx)
                yield dict(dataset=dataset, item=item, low_pass_khz=khz, scores=scores, top_ids=top_ids)
            done = start + len(records)
            elapsed = time.monotonic() - started
            print(f'{done}/{len(jobs)} in {elapsed:.1f}s, ETA {(len(jobs)-done)*elapsed/done:.0f}s', flush=True)


def summarize(row):
    values = {}
    for name, cfg in PARAMS.items():
        scores = row['scores'][name]
        if not scores or not all(math.isfinite(s) for s in scores):
            raise ValueError(f"Invalid {name} scores for {row['item']}")
        values[name] = max(scores) >= cfg['threshold']
    values['low_pass_khz'] = row['low_pass_khz']
    return dict(dataset=row['dataset'], item=row['item'], observed_degradation=values)


def publish(rows, output):
    keys = sources()
    if set(rows) != set(keys):
        raise ValueError(f'Incomplete coverage: {len(set(keys)-set(rows))} missing, '
                         f'{len(set(rows)-set(keys))} extra')
    lines = []
    for key in keys:
        row = summarize(rows[key])
        if (row['dataset'], row['item']) != key:
            raise ValueError(f'Incorrect key: {key}')
        lines.append(json.dumps(row, allow_nan=False))
    tmp = output.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audioset', type=Path, help='Directory containing <clip_id>.wav')
    p.add_argument('--mmip', type=Path, help='Directory containing <take>.wav or <take>/clean.flac')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--cache', type=Path, required=True, help='Separate directory for this run')
    p.add_argument('--output', type=Path, default=ROOT / 'metadata/observed_degradation.jsonl')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if min(args.batch, args.threads, args.workers) < 1:
        p.error('Batch, worker and thread counts must be positive')
    keys = sources()
    rows = {}
    valid = set(keys)
    for file in sorted(args.cache.glob('batch-*.json')):
        for row in json.loads(file.read_text()):
            key = (row['dataset'], row['item'])
            if key in rows or key not in valid:
                raise ValueError(f'Duplicate or unknown key: {key}')
            rows[key] = row
    jobs, missing = [], []
    available = {folder: set(folder.iterdir()) for folder in (args.audioset, args.mmip) if folder}
    for dataset, item in keys:
        if (dataset, item) in rows:
            continue
        directory = args.audioset if dataset == 'audioset' else args.mmip
        if directory is None:
            missing.append((dataset, item))
            continue
        path = directory / (item + '.wav')
        if path in available[directory]:
            jobs.append((dataset, item, path))
        elif directory / item in available[directory] and (directory / item / 'clean.flac').is_file():
            jobs.append((dataset, item, directory / item / 'clean.flac'))
        else:
            missing.append((dataset, item))
    print(f'{len(rows)} cached, {len(jobs)} ready, {len(missing)} missing: {missing[:10]}', flush=True)
    if args.check:
        return int(bool(missing))
    if jobs:
        args.cache.mkdir(parents=True, exist_ok=True)
        # Short clips first, then the longer MMIP takes.
        jobs.sort(key=lambda j: j[0])
        batch = []
        selected = jobs[:args.limit]
        for i, row in enumerate(extract(selected, args), 1):
            batch.append(row)
            if len(batch) == args.batch or i == len(selected):
                target = args.cache / f'batch-{len(rows):06}.json'
                tmp = target.with_suffix('.tmp')
                tmp.write_text(json.dumps(batch, allow_nan=False))
                tmp.replace(target)
                for r in batch:
                    rows[(r['dataset'], r['item'])] = r
                batch.clear()
    if args.limit and len(rows) < len(keys):
        return 0
    publish(rows, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
