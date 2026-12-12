---
name: super-resolution
description: "图片超分、语义细节增强、照片变清晰、高清修复、放大图片、提升分辨率、4K/6K/12K、upscale, enhance, restore, super-resolution. Use for image enlargement or detail enhancement in any workspace. Inspect missing semantic detail, reconstruct it when authorized, and verify native-pixel improvement; pixel resizing alone never completes a detail request."
---

# Super-Resolution

Decide the intended visual language before writing a prompt. Source semantics, backend execution, image quality, and final delivery are separate verdicts. For a requested nonphotographic 12K-detail result, read [12k-quality.md](references/12k-quality.md) before routing or approving any trial. File dimensions and valid anatomy do not establish sufficient effective detail. Real-ESRGAN enlarges an approved master; VOSR2 may creatively reconstruct missing photographic detail after a passing target-scale crop trial. For VOSR2 delivery, use the tested ANE hybrid with pinned conversion evidence and a same-device package plan. MPS-only VOSR2 is a diagnostic control, not a delivery entrypoint. Never switch routes silently after a failure.

## Mandatory detail-first contract

Apply this skill for ordinary enlargement and clarity requests even when the user does not say “semantic” or name this skill. Read this installed skill and execute its workflow from any workspace; resolve scripts, references and assets relative to this skill directory, never the caller's working directory.

- Before selecting a route, inspect the actual source at native pixels and identify the requested detail gain in focal subjects/materials. For “超分 / 变清晰 / 高清 / 增强细节”, added pixel dimensions, sharpening, denoising, or a Real-ESRGAN run alone cannot establish completion.
- If focal detail is missing, the clean lane is unavailable. Perform semantic reconstruction with an available image-edit generator under the approved truth mode, or the validated VOSR2 route after its crop gate. Preserve identity, text, geometry, intended blur and source style. A generic enhancement request does not authorize changing identity or claiming invented detail as recovered evidence.
- If reconstruction is unavailable or its native-pixel trial fails, report the concrete blocker and unfinished result. Never substitute resizing, sharpening, a different unverified backend, or a report marked pass.
- Before delivery, inspect paired source/final crops of the same focal regions at matched scale plus the final at 100%. State what visible semantic/material detail improved and check artifacts and protected content. No meaningful detail gain means failed detail enhancement, regardless of output dimensions. Do not invent measurements or visual passes.
- The clean lane is allowed only after inspection establishes that the requested detail already exists and only output size needs changing, or when the user explicitly requests resizing without reconstructed detail. Record the observed reason; do not assume this from a high source resolution.

## Resolution routing

Follow [resolution-routing.md](references/resolution-routing.md). Use the approved `target_look`: photography, including generated photographic style, supports a long edge of at most 6144 pixels; render, illustration, graphic and nonphotographic mixed targets support at most 12288. Mixed scenes with photographic subjects follow the photographic route. Choose the category from actual visible style; never relabel photographic pixels to gain 12K. Oversized requests must be rejected, not silently resized.

## User-selected quality target

When the user explicitly prefers balanced creative enhancement over extreme photographic fidelity, follow [creative-balanced.md](references/creative-balanced.md). Preserve dimensions, facial structure, expression, protected content and depth continuity; assess coherent visual detail without requiring authentic microtexture or individually resolved fibers. Keep previous strict photographic failures and write a separate, byte-bound review for the changed goal. This is an explicit target choice, never an automatic downgrade. Photographic targets are limited to 6K; apply [12k-quality.md](references/12k-quality.md) only to nonphotographic 12K targets.

## Hard gate

- Require macOS on arm64 Apple Silicon and PyTorch MPS with `PYTORCH_ENABLE_MPS_FALLBACK=0`.
- Run `apple_preflight.py` before model loading to report free space on the macOS swap and job volumes. Place runtime, weights, caches, scratch, and output on the chosen work volume; disk space is reported, not a fixed pass/fail threshold. Never delete user data.
- CUDA, CPU-only image inference, interpolation-only output, lower resolution, and unverified backend substitution are not supported. The VOSR2 ANE hybrid uses Core ML with some CPU-preferred operations, not a CPU model fallback; it requires macOS 15 or later and pinned package verification.
- Read [apple-runtime.md](references/apple-runtime.md) before execution.

## 1. Classify on receipt

Read [visual-routing.md](references/visual-routing.md). From the image, user request, and references, fill the visual contract in [native-review.json](assets/native-review.json) before writing any generation prompt:

- source and requested look: camera photograph, render, illustration, graphic, or mixed; identify the photographic subtype or artistic medium only when visible;
- truth mode: faithful restoration (source or same-subject evidence), creative reconstruction (plausible new detail), or evidence preserving (reversible enhancement only);
- source-supported structure and detail versus missing, smeared, compressed, deliberately simplified, or optically blurred areas;
- locked composition, identities, wording, geometry, color intent, focus, and other protected content.

If the user did not request a change of look, preserve the source look. Never claim an invented face or object detail was recovered. Do not force photorealism onto art, sharpen intended depth blur, or add generic noise as a substitute for material detail. Normalize the exact aspect ratio with `normalize_canvas.py` only after checking the crop; never stretch or silently discard important content.

## 2. Map risk and choose work

At 100%, inspect a representative sharp region and the worst salient region for people, anatomy, fabric, architecture, foliage, reflections, background, text, and boundaries where present. Record every acceptance-critical person in a subject manifest. Make one prioritized defect map: topology and protected content first, focal subjects and materials next, distant detail last. Preserve physically expected loss of detail from focus, distance, motion, haze, and illumination.
Before promoting a passing crop to a whole-image run, inspect each unique high-risk object in the full source at native pixels. A representative crop cannot approve an uninspected chain, cut surface, face, glyph, or other distinct structure; repair or exclude a structurally invalid source region before spending on the full canvas.

Before any generation, compare viable plans by expected image-edit calls, total submitted crop area, repeated review work, and full neural passes. `prepare_regions.py` records region count and gross crop coverage; this is a workload proxy, not a price quote. Choose the least work that still resolves every acceptance-critical defect. Do not start with local edits and later discover that a whole-image edit was necessary.

- **Clean lane:** source already contains the requested focal detail, with native-pixel evidence satisfying the mandatory detail-first contract; approve and enlarge once. Coherent anatomy alone is insufficient.
- **Local lane:** defects are sparse and the global look is stable; batch only affected regions. Merge nearby defects when they share context and all faces retain working density. Avoid duplicate crop overlap.
- **Global lane:** defects or style conversion affect most of the composition, or many local edits would repeat the same context; at most one whole-image edit, then only indispensable high-density repairs.
- **Evidence-preserving lane:** when exact identity or detail is required but no supporting pixels or references exist, report that limit; do not invent a claimed restoration.

For a camera-real target with widespread missing detail but stable source geometry, use VOSR2 only after a representative 4x face-and-material crop passes at native pixels. Use the [MPS–ANE hybrid](references/vosr2-ane.md) when its requirements are met. This is creative reconstruction, not identity restoration. Do not run VOSR2 on exact logos, text, or identities and do not apply Real-ESRGAN after it. The earlier VOSR 0.5B test failed its photographic quality gate and is not a delivery route.
Do not use a previous VOSR2 output as the input to another VOSR2 pass. For photographic 6K VOSR2, use an independently approved master with a 1536-pixel long edge for one exact 4x pass. Nonphotographic 12K needs a 3072-pixel long edge. Normalize from the original source explicitly, inspect and approve the new master; never generate 12K photography and shrink it to claim a 6K workflow. Source floors are execution/provenance requirements, not detail guarantees. Inspect native information and calculate every critical repair crop at its final projected scale.

Use a crop trial when its answer can change an expensive plan: uncertain style conversion, high-risk people/materials, or an untested prompt. For a camera-photo target with acceptance-critical people or enlargement above 2x, the Real-ESRGAN full run requires a byte-bound passing `--trial-review`; source resolution and source semantic approval do not waive this gate. Run a contextual crop at the selected model's native 4x, then compare both native output pixels and intended viewing scale against the source/reference. Review eyes, mouth, skin, fabric, and adjacent focus together. Instructions and the review format are in [apple-runtime.md](references/apple-runtime.md). Skip trials for clean low-risk nonphotographic work.
If the trial reveals painted skin, smeared construction, changed facial features, or material detail unrelated to the source, reject that source/route pairing before enlargement. A passing face-width or sharpness score cannot override it. When creative reconstruction is authorized, change the method explicitly: use an available image-edit generator to rebuild the recorded failures at sufficient native density, then register, review, and approve that new master or repair pack. Do not merely report the rejected trial as the task outcome, blend invented teeth into a claimed faithful restoration, or keep searching models without a production plan. A trial is diagnostic, not a deliverable.
Keep the crop's backend verdict separate from its visual verdict: verified ANE placement and a completed output do not approve appearance. If appearance fails, stop before the full image. Attribute the failure to ANE only after a completed, same-input MPS control isolates a backend difference; otherwise record the cause as undetermined. The control is a diagnostic experiment, never a silent fallback or delivery substitute.

For acceptance-critical photographic people, read [people-camera-realism.md](references/people-camera-realism.md). The semantic-stage face-width floors are fixed:

- 120 px or more: preferred;
- 80–119 px: permitted only when anatomy is already stable;
- below 80 px: mandatory contextual group or individual repair;
- below 48 px: creative reconstruction unless a sharper same-person reference exists.

Never lower a threshold to pass a report. Plan density at the requested final size, not just these working-stage floors. Never shrink an accepted high-density face or material repair back into the low-resolution master. Bind it to the master as a repair pack and composite it once onto the final enlarged canvas. For genuinely denser generated tiles, preserve their native detail with `stitch_tiles.py --output-scale`; see [sparse-region-repair.md](references/sparse-region-repair.md).

## 3. Reconstruct with layered prompts

Use [prompt-system.md](references/prompt-system.md) in priority order: immutable content → camera and geometry → subject structure → material construction → style-specific optics or mark-making → only relevant exclusions. Use one look module and only the scene cues visible in the crop from [scene-modules.md](references/scene-modules.md). Prompt at the scale actually visible: pores or stitching belong only where the projected size supports them. Group nearby subjects only when every included face reaches the required working density; otherwise use individual regions.

Fix invalid topology before texture, but do not force a separate pass when structure is already valid. Read [defect-repair.md](references/defect-repair.md) only for actual structural failures. Register accepted regions with [sparse-region-repair.md](references/sparse-region-repair.md).

## 4. Gate before neural enlargement

Run `build_contact_sheet.py --stage semantic` for acceptance-critical people. Its blur and duplicate metrics are prechecks only; they cannot approve facial semantics.
The sharpness precheck measures each face at a fixed 128 px reference width; raw Laplacian scores from source and 4x output pixels are not comparable. Never sharpen merely to raise this score.

Create one native-pixel review using [native-review.json](assets/native-review.json), containing:

- source look, requested look, truth mode, evidence for the choice, and explicit appearance passes for style consistency, material construction, spatial detail hierarchy, and optics or mark-making;
- scene checks and representative regions;
- for people: explicit passes for eyes/gaze, mouth/teeth, skin texture, identity/distinctness, hair/hands/anatomy, and wardrobe/material integration;
- one status, delivery strategy, and concrete note for every subject.

Set `image_sha256` to the inspected master bytes before approval. `approve_semantic_master.py` creates version 4 approvals and rejects stale, missing or failed checks. A subject below 80px or failing precheck requires `final_registered_repair`. Its target must cover the original face and mapped repaired face. The 120px face floor is a semantic working threshold, not a final-detail threshold. Recording requires `--subject-report` from the generated crop at `--stage repair`, with every face at least 120px. Native repair dimensions must support the final projected crop without another enlargement. Reuse existing manifests; never rerun preparation over accepted work.
For local repairs, the crop outside `target_box` is context for generation and registration, not permission to replace it. Compare target and neighboring background at the same scale and focus; high registration correlation does not establish depth-of-field or texture continuity.

Block enlargement on malformed anatomy, smeared or repeated texture, material detail unrelated to form, pseudo-text, broken perspective, lost intentional blur, unsupported style conversion, or unregistered repairs. For photographic people, also block empty eyes, black mouth cavities, wax skin, and cloned faces. Sharpness never overrides a semantic failure.

## 5. Enlarge and finish once

Run the selected route once: `apple_mps_upscale.py` for an approved Real-ESRGAN master, or the pinned VOSR2 command in [vosr2-ane.md](references/vosr2-ane.md) after its photographic crop gate. VOSR2 is verified only at 4x; never label a resized intermediate as equivalent. If an accepted native-density repair pack exists for the selected neural route, apply it once with its verified base and approval:

```bash
python scripts/composite_regions.py repair/regions-manifest.json final.png \
  --base mps-output.png --base-report mps-output.png.mps-report.json \
  --approval semantic-master.png.approval.json
```

Then inspect the exact final image at 100%, comparing the same risk regions to the approved master and intended look. Run `build_contact_sheet.py --stage final` for critical photographic people. Fill [final-review.json](assets/final-review.json) with actual passes and concrete notes. Finalization requires `--approval`, `--final-review`, ordered `--operation-report` files (neural first, then composite/export), and `--subject-report` for critical people. Every approved ID must appear, have at least 120px face width, and lie within an inspected final region. Failed/stale reviews, omitted repairs, broken hash chains and changed mode/ICC reject delivery. A valid runtime report cannot override a failed visual review. Keep only the evidence listed in [delivery-evidence.md](references/delivery-evidence.md).
Keep any full-scale base or tile workspace as scratch, not a second deliverable. After the final gate and reports, retain one full-resolution image in the delivery directory and remove only the exact rebuildable intermediate. If the image fails, retract its approval rather than presenting a report marked pass.
For nonphotographic targets, when both 12K and 6K are requested, use `downsample_delivery.py` on the version 2 approved 12K delivery and append its report to the original execution chain. Review and hash-bind each resolution separately in a separate delivery directory containing exactly one image. Downsampling an approved semantic/neural final is not an interpolation-only enhancement.

## Cost and retry rules

- Spend in this order: read-only inspection and plan → necessary crop trial → one batch of semantic edits → approval → one selected neural run → final review. Fail fast at each gate.
- Reuse the source/target visual contract across regions; each prompt adds only the local defect and relevant constraints. Do not resend the full task history or multiple full-size previews for every crop.
- Maximum one whole-image semantic generation and one full-image neural invocation per approved plan. A failed crop trial does not justify a whole-image run. A demonstrated runtime defect permits one narrowly corrected retry; record interrupted attempts and elapsed time.
- Generate all planned local repairs before the selected neural run; composite them in one final operation.
- A failed region invalidates only that region. Correct the diagnosed relationship and regenerate only that region; keep the approved base and other repairs. Final material or seam failures do not require another full neural run.
- Follow the user's iteration budget. When explicitly asked to continue until passing without a fixed repair count, keep iterating documented defects while a concrete change can improve them. Stop on an actual tool/resource failure or repeated unchanged defects with no viable authorized method; report the unresolved item, never claim completion. Do not repeat the same prompt with more quality adjectives or cascade neural passes.
- Keep the defect map, trial, and review as compact as the actual risk allows; avoid variants that do not change a decision.
- Use the small [job ledger](references/job-ledger.md) before the first generation or trial and log every actual attempt. Reuse accepted outputs by hash; separate call counts, model time and wall time. Missing token measurements remain unknown. Finish the image before skill maintenance or publication; an accepted technical report is not an accepted picture.

## Acceptance

The final pixels must preserve locked composition and content, match the requested look, and show coherent topology, material construction, scale-dependent detail, light, and depth. Photographic work must retain plausible optics and natural local variation; illustrated work must retain its own mark-making. A higher pixel count is not acceptance.
