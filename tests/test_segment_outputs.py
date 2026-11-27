"""CPU-only checks for actual-output capture/selection/assembly, no model loading."""
import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for package in ('segment_test', 'segment_test.director', 'segment_test.nodes'):
    mod = types.ModuleType(package)
    mod.__path__ = []
    sys.modules[package] = mod


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


packet = load('segment_test.director.segment_outputs', 'director/segment_outputs.py')
nodes = load('segment_test.nodes.segment_outputs', 'nodes/segment_outputs.py')


class Frames:
    """Identifiable frames implementing the tensor slicing contract used here."""
    def __init__(self, labels):
        self.labels = list(labels)
        self.shape = (len(self.labels), 2, 2, 3)

    def __getitem__(self, key):
        return Frames(self.labels[key])


class SegmentOutputsTest(unittest.TestCase):
    def test_actual_lengths_and_original_seams_not_requested_lengths(self):
        # UI may say 124/124/124; the executed tail trims yield 127/138/121.
        chunks = [Frames(['a'] * 127), Frames(['b'] * 138), Frames(['c'] * 121)]
        combined = Frames(['native-seam-a'] * 127 + ['native-seam-b'] * 138 + ['native-seam-c'] * 121)
        p = packet.capture_segment_outputs(combined, chunks,
            [types.SimpleNamespace(index=i) for i in range(3)], 'all', 24)
        p = packet.bind_final_images(p, [combined])
        self.assertEqual([r['frame_count'] for r in p['segments']], [127, 138, 121])
        middle, = nodes.MiniMaxH3SegmentFrames().select([p], [1], [object()])
        self.assertEqual(middle.labels, ['native-seam-b'] * 138)
        enhanced = Frames(['LMS-a'] * 127 + middle.labels + ['LMS-c'] * 121)
        result, = nodes.MiniMaxH3SegmentAssemble().assemble(p, enhanced)
        self.assertIs(result[0], enhanced)
        self.assertEqual(result[0].labels[127:265], middle.labels)

    def test_segment_export_consumes_backup_list_once_and_preserves_order(self):
        chunks = [Frames(['first'] * 127), Frames(['second'] * 138)]
        p = packet.capture_segment_outputs(chunks[-1], chunks,
            [types.SimpleNamespace(index=i) for i in range(2)], 'segments', 24)
        p = packet.bind_final_images(p, chunks)
        selected, = nodes.MiniMaxH3SegmentFrames().select([p], [1], [object(), object()])
        self.assertIs(selected, chunks[1])
        results, = nodes.MiniMaxH3SegmentAssemble().assemble(p, Frames(chunks[0].labels + chunks[1].labels))
        self.assertEqual([r.labels for r in results], [r.labels for r in chunks])

    def test_missing_segment_never_uses_another_person_or_clip(self):
        p = packet.capture_segment_outputs(None, [Frames(['x'] * 22)],
            [types.SimpleNamespace(index=3)], 'segments', 24)
        with self.assertRaisesRegex(ValueError, 'no actual output'):
            nodes.MiniMaxH3SegmentFrames().select([p], [0], [object()])
        self.assertEqual(nodes.MiniMaxH3SegmentFrames().select([p], [3], [object()])[0].shape[0], 22)

    def test_mismatched_runtime_data_fails_after_backup_not_by_guessing(self):
        p = packet.capture_segment_outputs(Frames(range(20)), [Frames(range(22))],
            [types.SimpleNamespace(index=0)], 'all', 24)
        with self.assertRaisesRegex(ValueError, 'do not match'):
            nodes.MiniMaxH3SegmentFrames().select([p], [0], [object()])
        p = packet.capture_segment_outputs(None, [Frames(range(22))],
            [types.SimpleNamespace(index=0)], 'segments', 24)
        with self.assertRaisesRegex(ValueError, 'changed'):
            nodes.MiniMaxH3SegmentAssemble().assemble(p, Frames(range(21)))
        self.assertIn('error', packet.bind_final_images(p, [Frames(range(1))]))

    def test_enabled_capture_prevents_poster_release(self):
        tree = ast.parse((ROOT / 'director/executor_core.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_release_segment_pixels')
        scope = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])), '<release>', 'exec'), scope)
        chunks = [Frames(range(127))]
        self.assertFalse(scope['_release_segment_pixels'](0, retain_frames=True,
            completed_outputs={0: chunks[0]}, completed_pre_refine={}, completed_refine_passes={},
            segment_outputs=chunks, segment_pre_refine=[], progress_pos={0: 0}))
        self.assertEqual(chunks[0].shape[0], 127)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == '_release_segment_pixels']
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(any(k.arg == 'retain_frames' for k in c.keywords) for c in calls))


if __name__ == '__main__':
    unittest.main()
