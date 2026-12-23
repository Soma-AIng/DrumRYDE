import json
import statistics
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.observed import PARAMS, ROOT, bandwidth_input, publish, segments, sources, summarize, top_score


class TestObserved(unittest.TestCase):
    def test_source_keys(self):
        keys = set(sources())
        self.assertEqual(len(keys), 5172)
        items = map(json.loads, (ROOT / 'metadata/items.jsonl').read_text().splitlines())
        bases = {(r['dataset'], r['item']) for r in items if r['source_domain'] == 'real'}
        self.assertEqual(len(bases), 109)
        self.assertTrue(bases <= keys)

    def test_published_metadata(self):
        table = ROOT / 'metadata/observed_degradation.jsonl'
        rows = list(map(json.loads, table.read_text().splitlines()))
        keys = [(r['dataset'], r['item']) for r in rows]
        self.assertEqual(keys, sources())
        for r in rows:
            self.assertEqual(set(r), {'dataset', 'item', 'observed_degradation'})
            obs = r['observed_degradation']
            self.assertEqual(set(obs), {'musical_context', 'additive', 'low_pass_khz'})
            for field in PARAMS:
                self.assertIsInstance(obs[field], bool)
            bw = obs['low_pass_khz']
            self.assertIn(type(bw), (int, float))
            self.assertTrue(0 < bw <= 22.05)

    def test_bandwidth_input(self):
        mono = np.array([[0.0], [0.5], [-0.5]])
        silent = np.zeros_like(mono)
        for stereo in (np.hstack([mono, silent]), np.hstack([silent, mono])):
            np.testing.assert_array_equal(bandwidth_input(stereo), mono / 2)
        for audio in (mono, np.hstack([mono, -mono]), np.hstack([silent, silent]),
                      np.hstack([mono, mono * 1e-8])):
            self.assertIs(bandwidth_input(audio), audio)

    def test_real_derivatives(self):
        items = map(json.loads, (ROOT / 'metadata/items.jsonl').read_text().splitlines())
        real = {r['id']: r for r in items if r['source_domain'] == 'real'}
        valid = set(sources())
        for row in real.values():
            source = real[row['base_id']] if row['base_id'] else row
            key = (row['dataset'], row['item'])
            self.assertEqual(key, (source['dataset'], source['item']))
            self.assertIn(key, valid)

    def test_calibration(self):
        for name, size in [('musical_context', 57), ('additive', 84)]:
            cfg = PARAMS[name]
            self.assertEqual(len(set(cfg['ast_ids'])), size)
            self.assertEqual(len(cfg['mean']), size)
            self.assertEqual(len(cfg['sd']), size)
            self.assertEqual(statistics.median(cfg['sd']), cfg['s0'])
            p = [0.] * 527
            j = cfg['ast_ids'][0]
            p[j] = cfg['mean'][0] + 2 * (cfg['sd'][0] + cfg['s0'])
            z, idx = top_score(p, cfg)
            self.assertEqual(idx, j)
            self.assertAlmostEqual(z, 2.)

    def test_duration(self):
        for seconds in (8, 10, 11, 20, 177, 291):
            spans = segments(seconds * 100, 100, 'mmip_cam1')
            self.assertEqual(spans[0].start, 0)
            self.assertEqual(spans[-1].stop, seconds * 100)
            self.assertTrue(all(s.stop-s.start <= 1000 for s in spans))
            self.assertTrue(all(a.stop >= b.start for a, b in zip(spans, spans[1:])))
        self.assertEqual(segments(1001, 100, 'audioset'), [slice(0, 1000)])

    def test_summary(self):
        row = dict(dataset='mmip_cam1', item='40', low_pass_khz=12.5,
                   scores={k: [0, 0, cfg['threshold']] for k, cfg in PARAMS.items()})
        data = summarize(row)['observed_degradation']
        for k in PARAMS:
            self.assertIs(data[k], True)
        self.assertEqual(data['low_pass_khz'], 12.5)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'result.jsonl'
            with self.assertRaises(ValueError):
                publish({}, out)
            self.assertFalse(out.exists())
