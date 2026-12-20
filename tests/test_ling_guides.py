"""CPU contract tests. No network or model downloads."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
from PIL import Image

from director import ling_guides as guides
from director.progress import report_director_segment_preview


class GuideTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root / 'test.png'
        Image.new('RGB', (64, 32), 'green').save(self.file)
        self.seg = NS(frame_count=124, index=0, task_key='r2v')
        self.plan = NS(segments=[self.seg], width=64, height=32, frame_rate=24)
        self.spec = dict(width=64, height=32, frames=124, protocol=guides.PROTOCOL,
                         mode='keyframes', fps=24, strength=1,
                         guides=[dict(frame=n, file='test.png') for n in (0, 62, 123)])
        folders = patch.dict('sys.modules', folder_paths=NS(get_input_directory=lambda: folder.name))
        folders.start()
        self.addCleanup(folders.stop)

    def timeline(self):
        return json.dumps(dict(segments=[dict(spatial=self.spec)]))

    def test_guides(self):
        guides.bind_guides(self.plan, self.timeline(), guides.PROTOCOL, False)
        ref = [dict(kind=k, latent=object()) for k in ('image','video')]
        latent = object()
        def attach(**kwargs):
            self.assertIs(kwargs['latent'],latent)
            self.assertEqual(tuple(kwargs['image'].shape),(1,32,64,3))
            meta = dict(kwargs['positive'][0][1])
            meta['minimax_keyframes'] = meta.get('minimax_keyframes', []) + [
                dict(resolved_frame_index=kwargs['frame_idx'], latent=object())]
            return NS(args=([[None,meta]],))
        with patch.dict('sys.modules',{'comfy_extras.nodes_minimax_h3':NS(MiniMaxH3AddGuide=NS(execute=attach))}):
            out = guides.inject_guides(self.seg, [[None,dict(minimax_refs=ref)]], latent, None,64,32,124)
            self.assertIs(out[0][1]['minimax_refs'], ref)
            self.assertIn('[0, 62, 123]',guides.verify_conditions(out, {1:1}, {1:1},self.seg.timed_guides))
            before = guides.disk_signature(self.timeline())
            Image.new('RGB',(64,32),'blue').save(self.file)
            self.assertNotEqual(before,guides.disk_signature(self.timeline()))
            with self.assertRaises(ValueError):
                guides.inject_guides(self.seg, [[None,{}]],latent,None,64,32,124)

    def test_validation(self):
        for change in [dict(width=32), dict(fps=25), dict(mode='depth'), dict(frames=107),
                       dict(guides=[dict(file='test.png',frame=i) for i in (5,5)]),
                       dict(guides=[dict(frame=124,file='test.png')]),
                       dict(guides=[dict(frame=0,file='../test.png')])]:
            with self.subTest(change=change), patch.dict(self.spec,change), self.assertRaises((ValueError,FileNotFoundError)):
                guides.bind_guides(self.plan,self.timeline(),guides.PROTOCOL,False)
        with self.assertRaises(ValueError):
            guides.bind_guides(self.plan,self.timeline(),'off',False)
        with self.assertRaises(ValueError):
            guides.verify_reference_slots(NS(index=0, refs=[NS(index=1)],ref_videos=[]),
                                          dict(refs=[dict(index=0,imageFile='missing.png')]))
        with self.assertRaises(ValueError):
            guides.verify_conditions([[None,{}]],{1:1},{},[])

    def test_preview_routing(self):
        srv = NS(client_id='socket',send_sync=Mock())
        ctx = NS(node_id='5',prompt_id='active')
        with patch.dict('sys.modules',{'server':NS(PromptServer=NS(instance=srv)),
                        'comfy_execution.utils':NS(get_executing_context=lambda:ctx)}):
            report_director_segment_preview('5',segment_index=0,image_b64='abc',live=True,step=1)
            event, data, client = srv.send_sync.call_args.args
            self.assertEqual((event, data['prompt_id'], client), ('minimax_director_preview','active','socket'))
            srv.client_id = None
            report_director_segment_preview('5',segment_index=0,image_b64='abc',live=True,step=2)
            self.assertEqual(srv.send_sync.call_count,1)
