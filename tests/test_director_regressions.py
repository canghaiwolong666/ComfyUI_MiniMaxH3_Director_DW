"""CPU regression suite. Set COMFYUI_PATH; run with the ComfyUI Python environment.

Model conditioning/sampling are replaced only in executor integration tests.
Tensor caches, audio resampling, FFmpeg encoding and output layout run for real.
"""
import contextlib
import copy
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
COMFY = os.environ.get('COMFYUI_PATH')
if COMFY:
    sys.path.insert(0, COMFY)
import comfy.cli_args
comfy.cli_args.args.cpu = True
import torch
import folder_paths

# Avoid starting plugin HTTP routes just to import test subjects.
for name, sub in [('h3_test', ''), ('h3_test.director', 'director'),
                  ('h3_test.nodes', 'nodes'), ('h3_test.lib', 'lib')]:
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT / sub)]
    sys.modules[name] = package

def module(name):
    return importlib.import_module('h3_test.' + name)

plan_module = module('director.plan')
cache = module('director.segment_cache')
audio = module('director.audio_export')
continuity = module('director.segment_continuity')
core = module('director.executor_core')
identity = module('director.segment_identity')
models = module('director.model_validation')
stream = module('director.stream_export')
export = module('lib.video_export')


def make_plan(ids=('a', 'b'), mode='all'):
    segments = [plan_module.SegmentPlan(i, i * 22, (i + 1) * 22, f'shot {key}', 't2v', 't2v', False)
                for i, key in enumerate(ids)]
    p = plan_module.DirectorPlan(
        frame_rate=24, total_frames=22 * len(ids), width=32, height=32,
        ref_max_size=32, output_mode='fixed', source_width=32, source_height=32,
        global_task_type='t2v', global_task_key='t2v', global_prompt='', global_refs=[],
        segments=segments, source_video=torch.zeros(1, 16, 16, 3), edit_mode='segment',
        raw={'timelineMode': 'prompt_batch', 'segments': [{'id': x} for x in ids],
             'output': {'audioMode': 'generate', 'exportMode': mode}}, export_mode=mode,
    )
    p.sample_sampler = 'res_multistep'
    p.sample_scheduler = 'simple'
    p.segment_status = {}
    p.validation_warnings = []
    return p


def pcm(value, sr=44100, seconds=0.1):
    return {'sample_rate': sr, 'waveform': torch.full((1, 1, round(sr * seconds)), value)}


class IsolatedOutput(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        patcher = patch.object(folder_paths, 'get_output_directory', return_value=str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)


class CacheTests(IsolatedOutput):
    def test_reorder_keeps_identity_and_pixels(self):
        p = make_plan()
        frames = torch.full((22, 32, 32, 3), .4)
        cache.save_segment_cache('test', p.segments[0], p, frames)
        moved = make_plan(('b', 'a'))
        self.assertEqual(identity.cache_slot(p.segments[0], p), identity.cache_slot(moved.segments[1], moved))
        loaded = cache.load_segment_cache('test', moved.segments[1], moved)
        self.assertIsNotNone(loaded)
        torch.testing.assert_close(loaded, frames, atol=1/255, rtol=0)
        moved.segments[1].prompt = 'different character'
        self.assertIsNone(cache.load_segment_cache('test', moved.segments[1], moved, allow_stale=True))

    def test_missing_metadata_and_incomplete_stage_never_fill_final(self):
        p = make_plan()
        seg = p.segments[0]
        frames = torch.zeros(22, 32, 32, 3)
        for stage in ('awaiting_confirmation', 'refine_failed'):
            p.segment_status = {}
            cache.save_segment_cache('test', seg, p, frames)
            self.assertIsNotNone(cache.load_segment_cache('test', seg, p))
            p.segment_status = {0: {'stage': stage}}
            cache.save_segment_cache('test', seg, p, frames)
            self.assertIsNone(cache.load_segment_cache('test', seg, p, allow_stale=True))

    def test_model_and_sampling_change_rejected_but_final_seed_retained(self):
        p = make_plan()
        cache.save_segment_cache('test', p.segments[0], p, torch.zeros(22,32,32,3))
        p.sample_seed = 99
        self.assertIsNotNone(cache.load_segment_cache('test', p.segments[0], p))
        p.sample_cfg = 2
        self.assertIsNone(cache.load_segment_cache('test', p.segments[0], p, allow_stale=True))
        p.sample_cfg = 1
        p.model_identity = 'different model'
        self.assertIsNone(cache.load_segment_cache('test', p.segments[0], p, allow_stale=True))

    def test_predecessor_edits_only_invalidate_continuous_shots(self):
        p = make_plan()
        p.continuity_enabled = True
        before = cache.first_pass_cache_fingerprint(p.segments[1], p)
        p.segments[0].prompt += ' new costume'
        after = cache.first_pass_cache_fingerprint(p.segments[1], p)
        self.assertNotEqual(before, after)
        p.segments[1].continuity_from_prev = False
        before = cache.first_pass_cache_fingerprint(p.segments[1], p)
        p.segments[0].prompt += ' blue'
        self.assertEqual(before, cache.first_pass_cache_fingerprint(p.segments[1], p))

    def test_external_slot_order_not_identity_and_empty_node_no_collision(self):
        p = make_plan()
        p.external_groups_witness = {'groups': [{'node':'12', 'slot':'group_0'}, {'node':'15', 'slot':'group_1'}]}
        original = identity.cache_slot(p.segments[0], p)
        p.external_groups_witness['groups'].reverse()
        p.external_groups_witness['groups'][1]['slot'] = 'group_1'
        self.assertEqual(original, identity.cache_slot(p.segments[1], p))
        p.external_groups_witness = {'groups': [{'node':''}, {'node':''}]}
        self.assertNotEqual(identity.cache_slot(p.segments[0], p), identity.cache_slot(p.segments[1], p))

    def test_failed_write_never_publishes_metadata(self):
        p = make_plan()
        seg = p.segments[0]
        cache.save_first_pass_cache('test', seg, p, av_latent={'samples':torch.ones(1)})
        with patch.object(cache, '_store_segment_frames', side_effect=OSError('disk full')):
            cache.save_first_pass_cache('test', seg, p, av_latent={'samples':torch.ones(1)}, frames=torch.zeros(2,32,32,3))
        self.assertIsNone(cache.load_first_pass_cache('test', seg, p))

    def test_inspection_uses_ui_index_with_hashed_slot(self):
        p = make_plan()
        cache.save_first_pass_cache('test', p.segments[1], p, av_latent={'samples':torch.ones(1)})
        status = cache.inspect_first_pass_cache('test', p)
        self.assertEqual(status['segments'][1]['index'], 1)
        self.assertTrue(status['segments'][1]['matches'])

    def test_insertion_and_fl2v_shot_ids_keep_cache_slots(self):
        p=make_plan(('a','b'))
        old=identity.cache_slot(p.segments[1],p)
        inserted=make_plan(('new','a','b'))
        self.assertEqual(old,identity.cache_slot(inserted.segments[2],inserted))
        fl=module('director.fl2v_timeline')
        shots=fl._normalize_shots([{'id':'shot1','durationSec':5},{'id':'shot2','durationSec':5}])
        self.assertEqual(shots[1]['cache_id'],'shot2')
        p.segments[0].cache_id='shot2'
        p.segments[1].cache_id='shot2'
        self.assertEqual(identity.cache_slot(p.segments[0],p),identity.cache_slot(p.segments[1],p))

    def test_unnamed_reference_image_content_invalidates_cache(self):
        p=make_plan(('a',));seg=p.segments[0]
        seg.refs=[plan_module.SegmentRef(0,torch.zeros(1,32,32,3))]
        before=cache.first_pass_cache_fingerprint(seg,p)
        seg.refs[0].tensor.fill_(1)
        self.assertNotEqual(before,cache.first_pass_cache_fingerprint(seg,p))

    def test_uncommitted_latents_cannot_pin_continuity(self):
        p=make_plan(('a',));seg=p.segments[0]
        cache.save_first_pass_cache('test',seg,p,av_latent={'samples':torch.ones(1)},low_carry={'samples':torch.ones(1)})
        root=cache._cache_root('test');idx=identity.cache_slot(seg,p)
        (root/f'seg_{idx:04d}.pre.meta.json').unlink()
        self.assertIsNone(cache.load_first_pass_av_latent('test',seg,p,allow_stale=True))
        self.assertIsNone(cache.load_first_pass_low_carry('test',seg,p,allow_stale=True))


class AudioTests(unittest.TestCase):
    def test_sequence_mix_slot_and_resampling(self):
        p = make_plan(('a',))
        s = p.segments[0]
        s.ref_audios = [plan_module.SegmentRefAudio(0, pcm(.25,22050)), plan_module.SegmentRefAudio(1, pcm(.75,48000))]
        p.raw['output']['sourceAudioMode'] = 'sequence'
        out = audio._ref_audio_for_segment(s,p)
        self.assertEqual(out['waveform'].shape, (1,2,8820))
        self.assertAlmostEqual(out['waveform'][0,0,1000].item(), .25, places=2)
        self.assertAlmostEqual(out['waveform'][0,0,7000].item(), .75, places=2)
        p.raw['output']['sourceAudioMode'] = 'mix'
        mixed = audio._ref_audio_for_segment(s,p)['waveform']
        self.assertEqual(mixed.shape[-1],4410)
        self.assertLessEqual(float(mixed.abs().max()),1)
        p.raw['output']['sourceAudioMode'] = 'slot2'
        self.assertAlmostEqual(audio._ref_audio_for_segment(s,p)['waveform'][0,0,1000].item(),.75,places=2)

    def test_generated_audio_different_rates_keep_duration(self):
        p=make_plan()
        result=audio._merge_generated_segment_audios(p,[pcm(.2,22050,1),pcm(.6,48000,1)],total_frames=48,fps=24,frame_counts=[24,24])
        self.assertEqual(result['sample_rate'],44100)
        self.assertEqual(result['waveform'].shape,(1,2,88200))
        self.assertAlmostEqual(result['waveform'][0,0,60000].item(),.6,places=2)

    def test_source_audio_omitted_shots_use_export_order(self):
        p=make_plan(('a','b','c'))
        p.global_task_key='r2v'
        p.raw['output']['audioMode']='source'
        for i,s in enumerate(p.segments):
            s.ref_audios=[plan_module.SegmentRefAudio(0,pcm((i+1)*.2,seconds=1))]
        p.export_segments=[p.segments[2],p.segments[0]]
        with patch.object(audio,'extract_timeline_audio',return_value=None):
            out,_=audio.build_director_audio_outputs(p,[torch.zeros(44,1,1,3)],export_segments=False,
                output_frame_end=44,segment_frame_counts=[22,22],audio_mode='source')
        self.assertAlmostEqual(out[0]['waveform'][0,0,1000].item(),.6,places=3)
        self.assertAlmostEqual(out[0]['waveform'][0,0,50000].item(),.2,places=3)

    def test_explicit_reference_overrides_source_video_track(self):
        p=make_plan(('a',));p.global_task_key='rv2v'
        p.raw['output'].update(audioMode='source',sourceAudioMode='slot2')
        p.segments[0].ref_audios=[plan_module.SegmentRefAudio(1,pcm(.7,seconds=1))]
        with patch.object(audio,'extract_timeline_audio',side_effect=AssertionError('explicit reference must win')):
            out=audio.prepare_segment_audio_for_file_export(p,p.segments[0],audio_dict=None,frame_count=22)
        self.assertAlmostEqual(out['waveform'][0,0,1000].item(),.7,places=3)


class ModelAndSeamTests(unittest.TestCase):
    def test_model_pairing_and_disabled_lora(self):
        valid=[{'kind':'unet_name','name':'h3_ref2va.safetensors','strength':1}]
        models.validate_model_chain(valid,{'r2v'})
        with self.assertRaises(ValueError):models.validate_model_chain(valid,{'i2v'})
        with self.assertRaises(ValueError):models.validate_model_chain(valid+[{'kind':'lora_name','name':'fl2v_turbo','strength':1}],{'r2v'})
        models.validate_model_chain(valid+[{'kind':'lora_name','name':'fl2v_turbo','strength':0}],{'r2v'})

    def test_hard_cut_and_missing_neighbor_bypass_all_seam_changes(self):
        p=make_plan();p.continuity_enabled=True
        left=torch.full((4,32,32,3),.1);right=torch.full((4,32,32,3),.9)
        with patch.object(continuity,'_unfreeze_held_tail',side_effect=AssertionError('must not touch hard cut')):
            p.segments[1].continuity_from_prev=False
            result=continuity.concat_continuous_chunks([left,right],p.segments,p)
            torch.testing.assert_close(result,torch.cat([left,right]))
            p.segments[1].continuity_from_prev=True;p.segments[1].index=3
            a,b=continuity.fix_continuity_pair(left,right,*p.segments,p)
            self.assertIs(a,left);self.assertIs(b,right)


@unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
class VideoTests(IsolatedOutput):
    def test_stream_spool_single_encode_frames_audio_and_cleanup(self):
        import av
        p=make_plan(mode='stream');p.continuity_enabled=False
        writer=stream.StreamExport(self.root,p)
        for i,s in enumerate(p.segments):
            writer.put(s,torch.full((22,32,32,3),.2+i*.4),pcm(.1,seconds=1))
        files,counts=writer.finish(p.segments)
        self.assertEqual(counts,[22,22]);self.assertFalse(list(self.root.glob('spool*')))
        with av.open(files['final']) as video:
            self.assertEqual(sum(1 for _ in video.decode(video=0)),44)
        with av.open(files['final']) as video:
            self.assertEqual(len(video.streams.audio),1)
            self.assertAlmostEqual(video.duration/av.time_base,44/24,delta=.1)

    def test_encoder_converts_in_bounded_chunks(self):
        sizes=[];original=export._frames_to_rgb_u8
        def convert(frames):sizes.append(len(frames));return original(frames)
        with patch.object(export,'_frames_to_rgb_u8',side_effect=convert):
            export.write_frames_to_mp4(self.root/'clip.mp4',torch.zeros(37,32,32,3),fps=24)
        self.assertEqual(sum(sizes),37);self.assertLessEqual(max(sizes),8)

    def test_dimension_error_keeps_recoverable_spool(self):
        p=make_plan(mode='stream');writer=stream.StreamExport(self.root,p)
        writer.put(p.segments[0],torch.zeros(22,32,32,3))
        writer.put(p.segments[1],torch.zeros(22,64,32,3))
        with self.assertRaises(RuntimeError):writer.finish(p.segments)
        self.assertTrue(list(self.root.glob('spool*.pt')))
        self.assertFalse((self.root/'timeline_final.mp4').exists())


class ExecutorTests(IsolatedOutput):
    def run_core(self,p,refine_result=None):
        def condition(**kw):return [],[],{'samples':torch.zeros(1),'length':kw['length']},'test'
        def decode(samples,*args,**kw):
            n=samples.get('length',22)
            return torch.full((n,32,32,3),.3),pcm(.2,seconds=n/24)
        with contextlib.ExitStack() as stack:
            for name, replacement in [('run_minimax_conditioning',condition),
                                      ('sample_single_stage',lambda **kw:kw['latent']),
                                      ('_decode_av_latent',decode),
                                      ('cleanup_segment_vram',lambda **kw:None),
                                      ('report_director_progress',lambda *args,**kw:None)]:
                stack.enter_context(patch.object(core,name,side_effect=replacement))
            if refine_result:
                stack.enter_context(patch.object(core,'apply_segment_refine',side_effect=lambda *args,**kw:(kw['samples'],refine_result)))
            return core.execute_director_plan_core(p,node_id='integration',model=object(),vae=object(),audio_vae=object(),clip=object(),
                clear_vram_between_segments=False)

    def test_normal_and_partial_run_cache_fill(self):
        p=make_plan();first=self.run_core(p)
        self.assertEqual(first[0].shape[0],44)
        partial=make_plan();partial.run_indices=frozenset({1})
        second=self.run_core(partial)
        self.assertEqual(second[0].shape[0],44)
        self.assertEqual(partial.segment_status[0]['stage'],'cached')

    def test_refine_failure_is_visible_and_not_final_cache(self):
        p=make_plan(('a',));p.refine={'enabled':True,'mode':'resample','denoise':.2,'confirm_first_pass':False}
        with patch.object(core,'refine_will_sample',return_value=True):
            result=self.run_core(p,'refine FAILED (test); used first pass')
        self.assertEqual(p.segment_status[0]['stage'],'refine_failed')
        self.assertIn('失败镜头',result[3])
        self.assertIsNone(cache.load_segment_cache('integration',p.segments[0],p,allow_stale=True))
        self.assertIsNotNone(cache.load_first_pass_cache('integration',p.segments[0],p))

    def test_confirmation_hold_never_saves_final(self):
        p=make_plan(('a',));p.refine={'enabled':True,'confirm_first_pass':True}
        with patch.object(core,'refine_will_sample',return_value=True),patch.object(core,'confirm_first_pass_enabled',return_value=True):
            result=self.run_core(p)
        self.assertTrue(result[7]);self.assertEqual(p.segment_status[0]['stage'],'awaiting_confirmation')
        self.assertIsNone(cache.load_segment_cache('integration',p.segments[0],p,allow_stale=True))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_stream_core_avoids_full_timeline_concat(self):
        p=make_plan(('a','b','c'),mode='stream')
        with patch.object(core,'concat_continuous_chunks',side_effect=AssertionError('must not concat')):
            result=self.run_core(p)
        self.assertEqual(result[4],[22,22,22])
        self.assertTrue(Path(p.stream_outputs['final']).is_file())
        self.assertTrue(all(len(t)==1 for t in result[1]))
        # Stream mode must also fill the unselected shots from cache.
        partial=make_plan(('a','b','c'),mode='stream');partial.run_indices=frozenset({1})
        with patch.object(core,'concat_continuous_chunks',side_effect=AssertionError('must not concat')):
            result=self.run_core(partial)
        self.assertEqual(result[4],[22,22,22])

    def test_refine_retry_reuses_first_pass_and_can_complete(self):
        p=make_plan(('a',));p.refine={'enabled':True,'mode':'refine','denoise':.2}
        with patch.object(core,'refine_will_sample',return_value=True):
            self.run_core(p,'refine FAILED (test); used first pass')
            second=self.run_core(p,'refine complete')
        self.assertIn('命中一采缓存',second[3])
        self.assertEqual(p.segment_status[0]['stage'],'complete')
        self.assertIsNotNone(cache.load_segment_cache('integration',p.segments[0],p))

    def test_final_layout_does_not_pad_omitted_shots_back_in(self):
        p=make_plan(('a','b','c'));p.run_indices=frozenset({1})
        result=self.run_core(p)
        common=module('nodes.director_common')
        output=common.finalize_director_outputs(p,result[0],result[1],result[3],
            segment_audios=result[2],segment_frame_counts=result[4])
        self.assertEqual(len(output),10)
        self.assertEqual(len(output[0][0]),22)
        self.assertEqual(output[3],22)
        self.assertEqual(p.segment_status[0]['stage'],'omitted')
        self.assertEqual(output[1][0]['waveform'].shape[-1],round(22/24*44100))

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_stream_layout_returns_lazy_video_and_blocks_image_branches(self):
        p=make_plan(mode='stream');result=self.run_core(p)
        common=module('nodes.director_common')
        from comfy_execution.graph_utils import ExecutionBlocker
        output=common.finalize_director_outputs(p,result[0],result[1],result[3],segment_frame_counts=result[4])
        self.assertIsInstance(output[0],ExecutionBlocker)
        self.assertEqual(output[8].__class__.__name__,'VideoFromFile')
        self.assertEqual(output[9],p.stream_outputs['final'])
        self.assertEqual(output[3],44)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_stream_hold_only_produces_first_pass_file(self):
        p=make_plan(('a',),mode='stream');p.refine={'enabled':True,'confirm_first_pass':True}
        with patch.object(core,'refine_will_sample',return_value=True),patch.object(core,'confirm_first_pass_enabled',return_value=True):
            result=self.run_core(p)
        self.assertEqual(set(p.stream_outputs),{'pre'})
        self.assertTrue(result[7]);self.assertTrue(Path(p.stream_outputs['pre']).is_file())


class WorkflowTests(unittest.TestCase):
    def test_links_and_known_model_families(self):
        for path in (ROOT/'example_workflows').glob('*.json'):
            with self.subTest(path=path.name):
                data=json.loads(path.read_text());nodes={n['id']:n for n in data['nodes']}
                self.assertNotIn('MiniMaxH3MemoryEfficientSageAttentionPatch',[n['type'] for n in nodes.values()])
                for link in data.get('links',[]):
                    lid,src,port,dst,slot,*_=link
                    self.assertIn(src,nodes);self.assertIn(dst,nodes)
                    self.assertEqual(nodes[dst]['inputs'][slot]['link'],lid)
                    self.assertIn(lid,nodes[src]['outputs'][port]['links'])
                if path.name in ('minimax_h3_director_external_groups_r2v.json','minimax_h3_director_二采_加速.json'):
                    for n in nodes.values():
                        named=n.get('widgets_values_named',{})
                        if n['type'] in {'UNETLoader','LoraLoaderModelOnly'}:
                            key='unet_name' if n['type']=='UNETLoader' else 'lora_name'
                            if key in named:self.assertEqual(named[key],n['widgets_values'][0])
                        if n['type']=='UNETLoader':self.assertIn('ref2va',n['widgets_values'][0].lower())
                        if n['type']=='LoraLoaderModelOnly' and n['widgets_values'][1]:
                            self.assertIn('ref2v',n['widgets_values'][0].lower())

if __name__=='__main__':unittest.main()
