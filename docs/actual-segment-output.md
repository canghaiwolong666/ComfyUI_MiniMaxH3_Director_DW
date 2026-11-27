# Actual segment output extension

This LinG extension makes decoded director segments available to downstream nodes.

- `MiniMaxH3Director.capture_segments`: optional, false by default.
- Output 8 (zero-based): `MMX_DIR_SEGMENTS`. Existing outputs 0–7 stay in place.
- Packet v1: `mode`, `fps`, and ordered `segments` containing the original `index`, decoded `frames`, and actual `frame_count`.
- Capture occurs after continuity tail alignment. In all-export mode, slices retain native seam processing and are bound to the finalized IMAGE output.
- In segmented export, retain full decoded frames instead of replacing finished segments with posters; audio/count layout uses the same final output order.
- `MiniMaxH3SegmentFrames` selects by index and waits for all backup SaveVideo outputs before downstream repair.
- `MiniMaxH3SegmentAssemble` validates actual frame counts and restores native all/segments IMAGE layout.

No requested duration or timeline frame count is used to split LMS input. Inconsistent outputs are reported by the downstream nodes, leaving the saved first-pass videos available for recovery. Full timeline execution is required by the client; partial execution is not enabled by this change.

Capturing retains host-memory tensors until postprocessing completes. Long timelines require more RAM. LMS still starts after Director has completed its first-pass timeline, not immediately after each segment.

The client and engine extension must be updated together. A stock eight-output engine remains usable without LMS, but the client rejects segmented LMS when this interface is unavailable. Restart the engine only when its running and pending queues are empty.

Validation: `python3 -m unittest discover -s tests -p 'test_segment_outputs.py' -v`. These CPU contract tests do not validate GPU inference quality.

## Reference-face extension

The optional reference redraw branch adds `MiniMaxH3ReferenceFaceTrack`, `MiniMaxH3SegmentAudio`, and `MiniMaxH3FaceAudio`. Tracking validates a single portrait when supplied, then detects the entire actual clip once. It uses detector input size 1280, retrying empty frames at 1920, with confidence 0.35 unchanged; boxes remain in original coordinates. No first-frame face is required.

An explicit left-to-right index identifies the actor in the first frame with enough detected faces. This cannot establish who stood where in an earlier unrecognizable view. A unique consecutive trajectory can advance that anchor to a larger face; a gap or ambiguous crossing stops advancement. Automatic reference matching searches later frames and requires the identity threshold plus a 0.05 best/second-best margin. These are conservative project heuristics, not identity guarantees.

Cached boxes, shot boundaries and per-shot selections are passed through upstream FaceRefine's `face_pick` contract. Its forward/backward tracking operates within each shot. Ambiguous or missing prefixes are excluded from refinement. Subsequent shots require a fresh identity match to the original video actor (or the supplied portrait in automatic mode); unresolved shots stay untouched instead of selecting another person by rank. PySceneDetect and a FaceRefine version supporting `face_pick` are required; dependency failures remain visible.

The portrait is returned separately for optional sampling conditioning. It does not replace video localization. No full-clip reliable target raises an explicit error after the original video has been saved. Logs include anchor frames, unresolved shots and unresolved prefix frames. Small-face detection is not a promise of recovered identity detail.

Audio helpers align using the packet's actual frame counts and the crop transform's `source` mapping. The renderer retains original audio for final export; the aligned crop audio is only an optional sampling constraint. These helpers preserve director sampling and its output slots.

`python3 -m unittest discover -s tests -p 'test_reference_face.py' -v` covers selection failure handling and audio alignment with CPU contract doubles. It does not prove GPU restoration quality. Both clip tracking and per-person compositing need visual review for crossing or occluded actors.
