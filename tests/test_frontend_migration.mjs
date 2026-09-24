import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const source = fs.readFileSync(new URL('../web/js/minimax_timeline.js', import.meta.url), 'utf8');
const start = source.indexOf('function isMiniMaxH3DirectorNode(');
const end = source.indexOf('\napp.registerExtension', start);
const graph = { links: [], getNodeById: () => ({ inputs: [{type:'STRING'}] }) };
const context = vm.createContext({ app: {graph} });
vm.runInContext(source.slice(start,end), context);
const names = ['images','audio','fps','frame_count','source_images','report','images_pre_refine','images_pre_face_refine'];
const node = {id:1, type:'MiniMaxH3Director', outputs:names.map(name=>({name})),
    addOutput(name,type){this.outputs.push({name,type});},removeOutput(i){this.outputs.splice(i,1);} };
context.normalizeDirectorOutputs(node);
assert.equal(node.outputs.length,10);
assert.equal(node.outputs[8].name,'stream_video');
assert.equal(node.outputs[9].name,'stream_file');
graph.links = [ {origin_id:1,origin_slot:9,target_id:2,target_slot:0},
                {origin_id:1,origin_slot:1,target_id:2,target_slot:0} ];
context.normalizeDirectorOutputs(node);
assert.equal(node.outputs.length,10,'migration is idempotent');
assert.equal(graph.links[0].origin_slot,9,'file output must not be rewritten to report');
assert.equal(graph.links[1].origin_slot,5,'legacy report link still migrates');
node.outputs = names.slice(0,6).map(name=>({name}));
context.normalizeDirectorOutputs(node);
assert.deepEqual(node.outputs.map(x=>x.name), [...names,'stream_video','stream_file']);
console.log('Frontend migration: passed (legacy outputs, new VIDEO/file ports, preserved file links, idempotence).');
