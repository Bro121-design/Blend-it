# [NON-LIVE ROADMAP] Extended Character Rigging QA Gates (`E401–E405`)

> **Status:** Future character-rigging QA gates (not emitted by `aether3d_build.py` v3.0).

- `E401–E404`: Pose-stress checks (0 unweighted vertices, `L_posed/L_rest >= 0.25`, volume drop `<= 40%`, 0 armor/body clips).
- `E405`: ARKit 52 facial checks (0 eyelid-eyeball penetrations, sealed blink, clean lip parting).
- Quad ratio `>= 0.97`, pole ratio `<= 0.10`, `ngon_count == 0`, texel density CV `<= 0.15`, albedo delighting `|corr(L_alb, AO)| <= 0.35`.
