# End-to-end replay

Starting fresh V2 detector, offline truck post-processing, and BoT-SORT export for 11 clips. Detector progress: end_to_end_replay/v2/PROGRESS.md.

Input verification checkpoint: 9/11 clips, 16411/21927 images hashed. [Live launcher status](end_to_end_replay/PROGRESS.md) · [Input verification log](end_to_end_replay/verify-inputs.log)

Input verification passed for all 21,927 images. [Live detector frame count](end_to_end_replay/v2/D1_PROGRESS.md) · [Detector log](end_to_end_replay/v2.log)

10:50:14 ICT: 320/21,927 detector frames. 120 frames in 64 seconds between logged checkpoints (1.88 FPS); at that pace ~3 h 12 min of inference remains before finalization and tracking.

Verified the live V2 configuration is byte-for-byte identical to the archived configuration (SHA-256 FFAE5970FBDC3DD31869A2F90EA304CB3F04EB99B5D8FF264F4A9ECA1292CEAC). Prediction equality is checked at the tracking export gate.

Detector done after 10851.8830071 s. Exporting tracker.

Complete in 11192.1408572 s. See end_to_end_replay/TIMING.json.
