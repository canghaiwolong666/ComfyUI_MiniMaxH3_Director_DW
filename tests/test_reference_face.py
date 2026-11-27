"""CPU contract tests: actor selection and exact-frame audio alignment, no GPU models."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for name in ('face_test', 'face_test.nodes', 'face_test.director', 'face_test.director.face_refine'):
    mod = types.ModuleType(name)
    mod.__path__ = []
    sys.modules[name] = mod


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


packet = load('face_test.director.segment_outputs', 'director/segment_outputs.py')
pack = types.ModuleType('face_test.director.face_refine.pack')
pack.detector_choices = lambda: ['face_yolov8m.pt']
sys.modules[pack.__name__] = pack
runs_module = load('face_test.nodes.face_runs', 'nodes/face_runs.py')
anchors_module = load('face_test.nodes.face_anchor', 'nodes/face_anchor.py')
face = load('face_test.nodes.reference_face', 'nodes/reference_face.py')


class Tensor:
    def __init__(self, data, waveform=False):
        self.data = list(data)
        self.waveform = waveform
        self.shape = (1, 1, len(self.data)) if waveform else (len(self.data), 768, 768, 3)
        self.dtype = 'float32'

    def __getitem__(self, key):
        key = key[-1] if isinstance(key, tuple) else key
        value = self.data[key]
        return Tensor(value if isinstance(key, slice) else [value], self.waveform)

    def __setitem__(self, key, value):
        self.data[key] = value.data

    def clone(self):
        return Tensor(self.data, self.waveform)

    def to(self, dtype):
        return self


class Boxes:
    def __init__(self, count):
        self.count = count
        self.xyxy = self

    def __len__(self):
        return self.count

    def tolist(self):
        return [[i * 100, 0, i * 100 + 50, 50] for i in range(self.count)]


class ReferenceFaceTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.report = 'identity: insightface threshold=0.280'
        test = self

        class Tracker:
            def run(self, **kwargs):
                test.calls.append(kwargs)
                return Tensor(range(22)), {'detected': [True] * 22, 'boxes': [0] * 22}, None, test.report

        self.tracker = Tracker
        self.detector_counts = [1, 2]
        detector = types.SimpleNamespace(predict=lambda *a, **kw: [types.SimpleNamespace(boxes=Boxes(self.detector_counts.pop(0) if len(self.detector_counts) > 1 else self.detector_counts[0]))])
        track = types.ModuleType('face_test.director.face_refine.track')
        track.load_detector = lambda _: detector
        track._to_bgr_u8 = lambda frame: frame
        self.context = patch.dict(sys.modules, {track.__name__: track, 'nodes': types.SimpleNamespace(NODE_CLASS_MAPPINGS={'H3FaceTrackCrop': Tracker})})
        backend = sys.modules[Tracker.__module__]
        backend._make_cut_detector = lambda _: (types.SimpleNamespace(process_frame=lambda *a: []), lambda i, fps: i)
        backend._segments = lambda count, cuts: [(0, count)]
        backend._iou = lambda a, b: 1.0 if a == b else 0.0
        backend._make_embedder = lambda *args: types.SimpleNamespace(
            embed=lambda images, boxes: [(box, [j]) for j, box in enumerate(boxes)])
        mm = types.ModuleType('comfy.model_management')
        mm.throw_exception_if_processing_interrupted = lambda: None
        self.mm_context = patch.dict(sys.modules, {'comfy': types.ModuleType('comfy'), 'comfy.model_management': mm})
        self.mm_context.start()
        self.addCleanup(self.mm_context.stop)
        self.context.start()
        self.addCleanup(self.context.stop)

    def prepare(self, position=1):
        return face.MiniMaxH3ReferenceFaceTrack().prepare(Tensor(range(124)), 'face_yolov8m.pt', position, 'fast', Tensor([99]))

    def test_detection_uses_real_scene_timecode_and_preserves_frame_indices(self):
        import numpy as np
        from scenedetect import FrameTimecode
        from scenedetect.detectors import AdaptiveDetector

        backend = sys.modules[self.tracker.__module__]
        seen = []
        cut_detector = AdaptiveDetector(adaptive_threshold=3.0)

        def process(frame, image):
            seen.append(frame.get_frames())
            return cut_detector.process_frame(frame, image)

        detector = types.SimpleNamespace(predict=lambda *a, **kw: [types.SimpleNamespace(boxes=Boxes(1))])
        with patch.object(backend, '_make_cut_detector', return_value=(types.SimpleNamespace(process_frame=process), FrameTimecode)):
            boxes, _, segments = anchors_module.detect_clip(np.zeros((8, 64, 64, 3), dtype=np.uint8), detector, backend)
        self.assertEqual(seen, list(range(8)))
        self.assertEqual(len(boxes), 8)
        self.assertEqual(segments, [(0, 8)])

    def test_explicit_target_uses_video_identity_and_keeps_reference_for_redraw(self):
        result = self.prepare()
        self.assertEqual(result[2].data, [99])
        self.assertEqual(self.calls[0]['select_index'], 1)
        self.assertIsNone(self.calls[0]['identity_reference'])
        self.assertTrue(self.calls[0]['identity_track'])
        self.assertEqual(self.calls[0]['absent_shots'], 'off')
        self.assertEqual((self.calls[0]['canvas_width'], self.calls[0]['canvas_height']), (768, 768))

    def test_local_position_tracking_does_not_need_portrait(self):
        self.detector_counts = [2]
        face.MiniMaxH3ReferenceFaceTrack().prepare(Tensor(range(124)), 'face_yolov8m.pt', 1, 'fast')
        self.assertEqual(self.calls[0]['select_index'], 1)
        with self.assertRaisesRegex(ValueError, '必须指定'):
            face.MiniMaxH3ReferenceFaceTrack().prepare(Tensor(range(124)), 'face_yolov8m.pt', -1, 'fast')

    def test_local_reference_is_cropped_separately_without_changing_identity_anchor(self):
        backend = sys.modules[self.tracker.__module__]
        calls = []
        def crop(image, box, w, h):
            calls.append((image.data, box, w, h))
            return Tensor([999])
        with patch.object(face, 'prepare_local_track', side_effect=lambda images, crops, transform, *args: (crops, transform, 'checked gaps')), \
             patch.object(backend, '_affine_crop', side_effect=crop, create=True):
            result = face.MiniMaxH3ReferenceFaceTrack().prepare(Tensor(range(124)), 'face_yolov8m.pt', 1, 'fast', Tensor([99]), True)
        self.assertEqual(result[2].data, [999])
        self.assertEqual(calls, [([99], (0, 0, 100.0, 100.0), 768, 768)])
        self.assertIsNone(self.calls[0]['identity_reference'])
        self.assertIn('checked gaps', result[3])

    def test_local_runs_split_time_gaps_and_join_in_order(self):
        transform = {'source': [0, 1, 5, 6, 7, 9], 'detected': [True] * 6}
        runs, timestamps = face.MiniMaxH3FaceRuns().split(Tensor(range(6)), transform)
        self.assertEqual([r.data for r in runs], [[0, 1], [2, 3, 4], [5]])
        self.assertEqual([t['source'] for t in timestamps], [[0, 1], [5, 6, 7], [9]])
        result, = face.MiniMaxH3FaceJoin().join(runs, [Tensor(range(6))], [transform])
        self.assertEqual(result.data, list(range(6)))
        with self.assertRaisesRegex(ValueError, '帧数不一致'):
            face.MiniMaxH3FaceJoin().join(runs[:-1], [Tensor(range(6))], [transform])

    def test_unresolved_interpolation_is_not_sampled_and_output_keeps_exact_timing(self):
        original = Tensor(range(12))
        transform = {'detected': [True]*3 + [False]*5 + [True]*4,
                     'source': list(range(12)), 'boxes': [0]*12, 'segments': [(0, 10), (10, 12)]}
        runs, timestamps = face.MiniMaxH3FaceRuns().split(original, transform)
        self.assertEqual([r.data for r in runs], [[0, 1, 2], [8, 9], [10, 11]])
        enhanced = [Tensor([v+100 for v in run.data]) for run in runs]
        result, = face.MiniMaxH3FaceJoin().join(enhanced, [original], [transform])
        self.assertEqual(result.data, [100, 101, 102, 3, 4, 5, 6, 7, 108, 109, 110, 111])
        self.assertEqual(original.data, list(range(12)))
        torch = types.SimpleNamespace(cat=lambda clips, dim: Tensor([v for c in clips for v in c.data], True))
        with patch.dict(sys.modules, {'torch': torch}):
            audio = {'waveform': Tensor(range(120), True), 'sample_rate': 240}
            self.assertEqual(face.MiniMaxH3FaceAudio().align(audio, timestamps[1], 24)[0]['waveform'].data,
                             list(range(80, 100)))
        # Equal total frames is not sufficient: each run must retain its own length.
        with self.assertRaisesRegex(ValueError, '帧数不一致'):
            face.MiniMaxH3FaceJoin().join([Tensor([1, 2]), Tensor([1, 2, 3]), enhanced[2]], [original], [transform])

    def test_rejects_all_absent_and_invalid_metadata(self):
        for transform in ({'detected': [False]*3},
                          {'detected': [True]*3, 'absent': [True]*3},
                          {'detected': [True]},
                          {'detected': [True]*3, 'source': [0, 2, 1]},
                          {'detected': [True]*3, 'segments': [(1, 3)]}):
            with self.assertRaises(ValueError):
                face.MiniMaxH3FaceRuns().split(Tensor(range(3)), transform)

    def test_short_gap_requires_unique_agreeing_paths_and_both_anchors(self):
        box = lambda x: (x, 0, 20, 20)
        path = [[box(4)], [box(8)], [box(12)]]
        self.assertEqual(runs_module.bidirectional_gap(box(0), box(16), path), [0, 0, 0])
        self.assertIsNone(runs_module.bidirectional_gap(box(0), box(200), path))
        self.assertIsNone(runs_module.bidirectional_gap(box(0), box(16), [path[0], [], path[2]]))
        self.assertIsNone(runs_module.bidirectional_gap(box(0), box(16), [path[0], [box(8), box(9)], path[2]]))
        self.assertIsNone(runs_module.bidirectional_gap(box(0), box(16), [[box(8)]]*9))

    def test_gap_recovery_updates_crop_mask_and_smooths_unresolved_edges(self):
        count = 20
        transform = {'boxes': [(0, 0, 125, 125)]*count, 'canvas': (768, 768),
                     'src_size': (768, 768), 'face_rect': [(0, 0, 307.2, 307.2)]*count,
                     'detected': [True, False, False] + [True]*4 + [False]*9 + [True]*4}
        detector = types.SimpleNamespace(predict=lambda *a, **kw: [types.SimpleNamespace(boxes=Boxes(1))])
        backend = types.SimpleNamespace(_affine_crop=lambda frame, *args: frame)
        mm = types.ModuleType('comfy.model_management')
        mm.throw_exception_if_processing_interrupted = lambda: None
        with patch.dict(sys.modules, {'comfy': types.ModuleType('comfy'), 'comfy.model_management': mm}):
            crops, updated, note = runs_module.prepare_local_track(Tensor(range(count)), Tensor(range(count)), transform, detector, backend)
        self.assertEqual(updated['detected'], [True]*7 + [False]*9 + [True]*4)
        self.assertEqual(updated['weights'], [1, 1, 1, 1, .75, .5, .25] + [0]*9 + [.25, .5, .75, 1])
        self.assertIn('recovered=2', note)
        self.assertEqual(crops.data, list(range(count)))
        self.assertFalse(transform['detected'][1])

    def test_missing_actor_is_an_error_not_clamped_to_another_person(self):
        self.detector_counts = [1, 1]
        with self.assertRaisesRegex(ValueError, '无法绑定第 2 人'):
            self.prepare()
        self.assertEqual(self.calls, [])

    def test_wide_opening_uses_later_anchor_and_passes_exact_frame_boxes(self):
        # Reference, two resolutions on frame 0, then two resolutions on frame 1.
        self.detector_counts = [1, 0, 0, 0, 0, 2]
        result = self.prepare()
        self.assertEqual(result[1]['detected'][:2], [False, False])
        self.assertEqual(result[1]['weights'][:2], [0, 0])
        pick = self.calls[0]['face_pick']
        self.assertEqual(pick['frames'], 124)
        self.assertEqual(pick['boxes'][:2], [[], []])
        self.assertEqual(pick['picks'], [{'segment': [0, 124], 'frame': 2, 'box': 1}])
        self.assertEqual(len(pick['confs']), 124)

    def test_no_faces_anywhere_reports_no_enhancement(self):
        self.detector_counts = [1, 0]
        with self.assertRaisesRegex(ValueError, '整段视频.*未执行增强'):
            self.prepare()
        self.assertEqual(self.calls, [])

    def test_collage_rejected_before_tracking(self):
        self.detector_counts = [2]
        with self.assertRaisesRegex(ValueError, '不能使用拼图'):
            self.prepare()
        self.assertEqual(self.calls, [])

    def test_identity_backend_downgrade_is_visible_failure(self):
        self.report = 'identity: insightface unavailable, tracking by continuity: model missing'
        with self.assertRaisesRegex(ValueError, '身份跟踪未就绪'):
            self.prepare()

    def test_weak_auto_match_does_not_repair_first_face(self):
        embedder = types.SimpleNamespace(embed_reference=lambda *a: [1], embed=lambda *a: [([0, 0, 50, 50], [1])],
                                        best_match=lambda *a: (0, 0.1), default_threshold=0.28)
        backend = sys.modules[self.tracker.__module__]
        with patch.object(backend, '_make_embedder', return_value=embedder, create=True):
            with self.assertRaisesRegex(ValueError, '指定首次可识别画面从左第几人'):
                self.prepare(-1)
        self.assertEqual(self.calls, [])

    def test_anchor_advancement_stops_at_ambiguity(self):
        small = [0, 0, 10, 10]
        larger = [0, 0, 14, 14]
        large = [0, 0, 20, 20]
        self.assertEqual(anchors_module.advance_anchor([[small], [larger], [large]], 0, 0, 3), (2, 0))
        self.assertEqual(anchors_module.advance_anchor([[small], [larger, larger], [large]], 0, 0, 3), (0, 0))
        self.assertEqual(anchors_module.advance_anchor([[small], [], [large]], 0, 0, 3), (0, 0))

    def test_false_small_left_hit_is_not_the_first_actor(self):
        false = [0, 40, 8, 51]
        left = [[100, 0, 100+h, h] for h in (10, 15, 22, 33, 40)]
        right = [[200, 0, 200+h, h] for h in (10, 15, 22, 33, 40)]
        boxes = [[false, left[0], right[0]]] + [[left[i], right[i]] for i in range(1, 5)]
        backend = sys.modules[self.tracker.__module__]
        with patch.object(anchors_module, 'detect_clip', return_value=(boxes, [[1]*len(b) for b in boxes], [(0, 5)])):
            pick = anchors_module.build_face_pick(Tensor(range(5)), None, backend, 0, None, 'face')
        self.assertEqual(pick['picks'], [{'segment': [0, 5], 'frame': 3, 'box': 0}])
        self.assertEqual(pick['unresolved_prefix'], [])

    def test_tiny_or_unembeddable_faces_cannot_become_anchor(self):
        backend = sys.modules[self.tracker.__module__]
        boxes = [[[0, 0, 8, 11]]] * 8
        embedder = backend._make_embedder()
        self.assertIsNone(anchors_module.position_anchor(Tensor(range(8)), boxes, 0, 8, 0, embedder, backend))
        boxes = [Boxes(2).tolist()] * 8
        embedder.embed = lambda *args: [(boxes[0][1], [77])]
        # Failure to embed the selected left actor must not select the right actor.
        self.assertIsNone(anchors_module.position_anchor(Tensor(range(8)), boxes, 0, 8, 0, embedder, backend))

    def test_cut_does_not_reuse_left_rank_for_another_actor(self):
        backend = sys.modules[self.tracker.__module__]
        boxes = [Boxes(2).tolist() for _ in range(4)]
        embedder = types.SimpleNamespace(embed=lambda *a: [(boxes[0][1], [77])])
        with patch.object(anchors_module, 'detect_clip', return_value=(boxes, [[1, 1]]*4, [(0, 2), (2, 4)])), \
             patch.object(backend, '_make_embedder', return_value=embedder, create=True), \
             patch.object(anchors_module, 'identity_match', return_value=None) as match:
            pick = anchors_module.build_face_pick(Tensor(range(4)), None, backend, 1, None, 'face')
        self.assertEqual(pick['picks'], [{'segment': [0, 2], 'frame': 0, 'box': 1},
                                        {'segment': [2, 4], 'absent': True}])
        self.assertEqual(match.call_args.args[5], [77])

    def test_automatic_reference_searches_beyond_opening_frame(self):
        backend = sys.modules[self.tracker.__module__]
        boxes = [[], Boxes(2).tolist()]
        embedder = types.SimpleNamespace(embed_reference=lambda *a: [88])
        with patch.object(anchors_module, 'detect_clip', return_value=(boxes, [[], [1, 1]], [(0, 2)])), \
             patch.object(backend, '_make_embedder', return_value=embedder, create=True), \
             patch.object(anchors_module, 'identity_match', return_value=(1, 1)):
            pick = anchors_module.build_face_pick(Tensor(range(2)), None, backend, -1, Tensor([99]), 'face')
        self.assertEqual(pick['picks'], [{'segment': [0, 2], 'frame': 1, 'box': 1}])

    def test_identity_match_rejects_similar_candidates_and_uses_later_frame(self):
        boxes = [Boxes(2).tolist()]*2
        embedder = types.SimpleNamespace(default_threshold=.28,
            embed=lambda images, boxes: [(boxes[0], .5), (boxes[1], .49 if images.data[0] == 0 else .2)],
            best_match=lambda candidates, ref: (0, candidates[0][1]))
        backend = types.SimpleNamespace(_iou=lambda a, b: 1 if a == b else 0)
        result = anchors_module.identity_match(embedder, Tensor(range(2)), boxes, 0, 2, [99], backend)
        self.assertEqual(result, (1, 0))

    def test_audio_uses_actual_counts_and_segment_list_output(self):
        frames = [Tensor(range(127)), Tensor(range(138))]
        p = packet.capture_segment_outputs(Tensor(range(265)), frames,
            [types.SimpleNamespace(index=i) for i in range(2)], 'all', 24)
        audio = {'waveform': Tensor(range(2650), True), 'sample_rate': 240}
        selected, = face.MiniMaxH3SegmentAudio().select([p], [1], [audio])
        self.assertEqual(selected['waveform'].data, list(range(1270, 2650)))
        p['mode'] = 'segments'
        separate = [{'waveform': Tensor(range(1270), True), 'sample_rate': 240}, {'waveform': Tensor(range(1380), True), 'sample_rate': 240}]
        selected, = face.MiniMaxH3SegmentAudio().select([p], [1], separate)
        self.assertEqual(selected['waveform'].data, list(range(1380)))
        with self.assertRaisesRegex(ValueError, 'layout'):
            face.MiniMaxH3SegmentAudio().select([p], [1], [audio])

    def test_face_audio_follows_retained_source_frames(self):
        torch = types.SimpleNamespace(cat=lambda clips, dim: Tensor([v for clip in clips for v in clip.data], True))
        audio = {'waveform': Tensor(range(80), True), 'sample_rate': 240}
        with patch.dict(sys.modules, {'torch': torch}):
            result, = face.MiniMaxH3FaceAudio().align(audio, {'source': [1, 3, 6], 'boxes': [0] * 3}, 24)
            self.assertEqual(result['waveform'].data, list(range(10, 20)) + list(range(30, 40)) + list(range(60, 70)))
            with self.assertRaisesRegex(ValueError, 'exceed'):
                face.MiniMaxH3FaceAudio().align(audio, {'source': [9], 'boxes': [0]}, 24)


if __name__ == '__main__':
    unittest.main()
