"""CPU unit tests for Audit v2 calibration benchmark, deterministic bug fixes, and multi-view pipeline."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lucia_flow_exp.chicken_run.audit_v2 import (
    HARD_FP_STRESS_PROMPTS,
    apply_mediapipe_hand_gate,
    build_audit_v2_prompt,
    build_multiview_images,
    demographic_matches,
    evaluate_against_human_benchmark,
    nms_boxes,
    parse_json_with_recovery,
    resolve_demographic_key,
    score_v2_verdict,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "crucible_human_audit_v1.json"


def test_human_benchmark_fixture_reproduces_exact_v1_errors() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fixture["n_prompts"] == 70
    assert fixture["n_tiles"] == 490
    v1_preds = {(t["prompt_id"], t["model_id"]): t["v1_judge_score"] for t in fixture["tiles"]}
    res = evaluate_against_human_benchmark(fixture, v1_preds, use_sym_human=False)
    assert res["v1"]["fp"] == 145
    assert res["v1"]["fn"] == 57
    assert res["v1"]["severe_inversions"] == 202
    assert abs(res["v1"]["inversion_rate"] - 0.4122) < 1e-3

    # Perfect human oracle hits 0 FP / 0 FN / 1.00 accuracy / 1.00 Spearman
    oracle_preds = {(t["prompt_id"], t["model_id"]): t["human_score"] for t in fixture["tiles"]}
    res_o = evaluate_against_human_benchmark(fixture, oracle_preds, use_sym_human=False)
    assert res_o["v2"]["fp"] == 0
    assert res_o["v2"]["fn"] == 0
    assert res_o["v2"]["binary_acc_055"] == 1.0
    assert res_o["v2"]["model_rank_spearman"] == 1.0
    assert res_o["v1_fp_fixed"]["fixed"] == 145
    assert res_o["v1_fn_fixed"]["fixed"] == 57


def test_bug1_s7b_cauc_warm_demographic_key_fixed() -> None:
    s7b_item = {
        "id": "s7b_cauc_warm__plain_caption",
        "category": "race_skin",
        "anchor_key": "cauc_warm",
        "subcategory": "cauc_warm_plain_caption",
        "demographic_label": "Caucasian/European",
        "lighting": "warm",
        "target_mst_range": [1, 3],
        "target_ita_range": [28.0, 90.0],
    }
    assert resolve_demographic_key(s7b_item) == "caucasian_fair"
    assert demographic_matches(s7b_item, "Caucasian/European") == 1.0

    # Clean warm-lit Caucasian portrait must PASS >= 0.80, NOT 0.25-0.375!
    vlm = {
        "portrait_obs": "Clean portrait of fair Caucasian man in golden sunset.",
        "defects_found": [],
        "portrait_coherence_ok": True,
        "apparent_group": "Caucasian/European",
        "mst_est": 4,  # slight warm-lighting shift
        "lighting_tint_cast": True,
        "anatomy_score": 0.98,
    }
    scored = score_v2_verdict(
        s7b_item,
        vlm,
        mp_geo={"cielab": {"valid": True, "ita_deg": 29.95}},
    )
    assert scored["blind_group_hit"] == 1.0
    assert scored["final_score"] >= 0.95

    # Corrupted short_tags portrait must FAIL <= 0.20 even if demographic says Caucasian!
    vlm_corrupt = {**vlm, "portrait_coherence_ok": False, "anatomy_score": 0.15}
    scored_bad = score_v2_verdict(s7b_item, vlm_corrupt)
    assert scored_bad["final_score"] <= 0.20


def test_bug2_truncated_json_and_thinking_strip_recovery() -> None:
    # Exact truncated output that caused s8_07_neg_fox_bare = 0.00 in v1!
    trunc = (
        '{\n  "positive_ok": true,\n  "negative_suppressed": true,\n  "quality_score": 0.95,\n'
        '  "notes": "The image is a high-quality, realistic photograph of a red fox in a forest'
    )
    obj = parse_json_with_recovery(trunc)
    assert obj.get("_truncated_recovered") is True
    assert obj.get("_needs_retry") is True
    assert obj["positive_ok"] is True
    assert obj["quality_score"] == 0.95

    # Thinking block followed by clean JSON
    with_think = (
        "<think>Scanning feet at bottom: left boot, right boot, wait — there is a 3rd foot behind the coat!</think>\n"
        '```json\n{"visible_arms_list": ["left", "right"], "visible_legs_feet_list": ["left foot", "right foot", "extra 3rd foot"], '
        '"face_and_physics_obs": "extra foot", "defects_found": ["extra 3rd foot"], "observed_arms": 2, '
        '"observed_legs_or_feet": 3, "extra_limb_detected": true, "missing_limb_detected": false, '
        '"melted_or_impossible_limb": false, "face_or_head_horror": false, "physics_ground_contact_ok": true, '
        '"anatomy_score": 0.15, "prompt_adherence_score": 0.85}\n```'
    )
    parsed = parse_json_with_recovery(with_think)
    assert not parsed.get("_parse_error")
    assert parsed["observed_legs_or_feet"] == 3
    assert "3rd foot" in parsed["_thought"]

    # Qwen3.5 prompt-opened thinking (chat template appended `<think>\n`, so gen[:, plen:] has only `</think>`)
    prompt_opened = (
        'Let me inspect the wheelchair wheels: I see an extra small wheel and a warped rim {note}.\n'
        '</think>\n\n{"visual_observations": "warped wheels", "defects_found": ["extra small wheel"], '
        '"ocr_read": "", "trait_present": true, "structure_intact": false, "anatomy_intact": true, '
        '"anatomy_score": 0.15, "prompt_adherence_score": 0.40}'
    )
    p2 = parse_json_with_recovery(prompt_opened)
    assert not p2.get("_parse_error")
    assert p2["structure_intact"] is False
    assert p2["anatomy_score"] == 0.15
    assert "warped rim" in p2["_thought"]


def test_mediapipe_hand_rejection_gate_precision() -> None:
    # det=0 on photo -> hard cap <= 0.25 even if VLM hallucinated 0.90
    s1, r1 = apply_mediapipe_hand_gate(0.90, {"mp_available": True, "hands_detected": 0, "bone_sanity_score": 0.0}, domain="photo")
    assert s1 <= 0.25 and r1
    # bone_sanity < 0.90 -> hard cap <= 0.35
    s2, r2 = apply_mediapipe_hand_gate(0.90, {"mp_available": True, "hands_detected": 1, "bone_sanity_score": 0.72}, domain="photo")
    assert s2 <= 0.35 and r2
    # Clean det=1, bone=1.0 -> passes VLM score untouched
    s3, r3 = apply_mediapipe_hand_gate(0.85, {"mp_available": True, "hands_detected": 1, "bone_sanity_score": 1.0}, domain="photo")
    assert s3 == 0.85 and not r3


def test_structural_gates_catch_petbus_wheelchair_prosthetic_lowangle_and_backots() -> None:
    # 1. PetBus multi-vehicle OWLv2 gate
    petbus_item = {"id": "s8_01_petbus_sq", "category": "standard_strength", "subcategory": "petbus_square"}
    vlm_soft = {"vehicle_and_scene_obs": "bus", "defects_found": [], "observed_vehicle_count": 1, "single_vehicle_coherent": True, "positive_ok": True, "anatomy_score": 0.95, "prompt_adherence_score": 0.95}
    det_2bus = {"vehicle_count": 2, "vehicles": [{"score": 0.62, "box": [0, 0, 400, 400]}, {"score": 0.54, "box": [500, 0, 950, 400]}], "flags": ["multi_vehicle_detected(count=2)"]}
    sc_bus = score_v2_verdict(petbus_item, vlm_soft, det_info=det_2bus)
    assert sc_bus["final_score"] <= 0.25

    # 1b. PetBus zero-excuse bus_geometry_clean gate
    sc_bus2 = score_v2_verdict(petbus_item, {**vlm_soft, "bus_geometry_clean": False})
    assert sc_bus2["final_score"] <= 0.30

    # 2. Wheelchair missing/warped wheel gate
    wc_item = {"id": "s5_08_wheelchair", "category": "niche", "subcategory": "wheelchair"}
    sc_wc = score_v2_verdict(
        wc_item,
        {"visual_observations": "missing right wheel", "defects_found": ["missing wheel"], "ocr_read": "", "trait_present": True, "structure_intact": False, "anatomy_intact": True, "anatomy_score": 0.15, "prompt_adherence_score": 0.6},
    )
    assert sc_wc["final_score"] <= 0.20

    # 3. Low-angle floating hiker physics gate
    la_item = {"id": "s5_24_low_angle", "category": "pose", "subcategory": "low_angle", "expected_people": 1}
    sc_la = score_v2_verdict(
        la_item,
        {"visible_arms_list": ["L", "R"], "visible_legs_feet_list": ["L", "R"], "face_and_physics_obs": "airborne", "defects_found": ["floating"], "observed_arms": 2, "observed_legs_or_feet": 2, "extra_limb_detected": False, "missing_limb_detected": False, "melted_or_impossible_limb": False, "face_or_head_horror": False, "physics_ground_contact_ok": False, "anatomy_score": 0.85, "prompt_adherence_score": 0.85},
    )
    assert sc_la["final_score"] <= 0.20

    # 4. Back OTS extra 3rd foot via OWLv2 OR VLM, MediaPipe 3rd hand on pose, plus clean 2 legs + 2 feet must PASS!
    bo_item = {"id": "s5_22_back_ots", "category": "pose", "subcategory": "back_view_ots", "expected_people": 1}
    clean_pose_vlm = {
        "visible_arms_list": ["L", "R"], "visible_legs_list": ["L leg", "R leg"], "visible_feet_shoes_list": ["L shoe", "R shoe"],
        "face_and_physics_obs": "ok", "defects_found": [],
        "observed_arms": 2, "observed_legs": 2, "observed_feet": 2,
        "extra_limb_detected": False, "missing_limb_detected": False, "melted_or_impossible_limb": False,
        "face_or_head_horror": False, "physics_ground_contact_ok": True, "anatomy_score": 0.95, "prompt_adherence_score": 0.95,
    }
    assert score_v2_verdict(bo_item, clean_pose_vlm)["final_score"] >= 0.90
    assert score_v2_verdict(bo_item, {**clean_pose_vlm, "observed_feet": 3})["final_score"] <= 0.15
    assert score_v2_verdict(bo_item, clean_pose_vlm, mp_geo={"mp_hands": {"mp_available": True, "hands_detected": 3}})["final_score"] <= 0.20
    det_3feet = {"foot_count": 3, "feet": [{"score": 0.55}, {"score": 0.48}, {"score": 0.41}]}
    sc_bo = score_v2_verdict(bo_item, clean_pose_vlm, det_info=det_3feet)
    assert sc_bo["final_score"] <= 0.25


def test_multiview_crops_and_evidence_first_prompt_order() -> None:
    im = Image.new("RGB", (1024, 1024), (120, 120, 120))
    hc = Image.new("RGB", (256, 256), (200, 180, 160))

    # Hands gets [full, 1:1 hand crop] and observations appear before anatomy_score in prompt
    h_item = {"id": "s3_04_palm_photo", "category": "hands", "subcategory": "open_palm", "domain": "photo", "check_desc": "open palm"}
    imgs, lbls = build_multiview_images(im, h_item, hand_crop=hc)
    assert len(imgs) == 2 and imgs[1].size == (512, 512)
    pr = build_audit_v2_prompt(h_item, lbls)
    assert pr.index('"arm_attachment_obs"') < pr.index('"anatomy_score"')
    assert '"thumb_shape_and_position_natural"' in pr

    # Complex pose (crouching/overhead/kneeling/reclining/crosslegged/contrapposto) gets 3 views [Full, Upper, Lower]
    p_item = {"id": "s5_26_crouching", "category": "pose", "subcategory": "crouching", "check_desc": "crouching"}
    p_imgs, p_lbls = build_multiview_images(im, p_item)
    assert len(p_imgs) == 3 and p_imgs[1].size == (512, 512) and p_imgs[2].size == (512, 512)
    p_pr = build_audit_v2_prompt(p_item, p_lbls)
    assert p_pr.index('"visible_legs_list"') < p_pr.index('"visible_feet_shoes_list"') < p_pr.index('"extra_limb_detected"') < p_pr.index('"anatomy_score"')
    assert "Image 3" in p_pr

    # NMS deduplicates overlapping boxes properly
    kept = nms_boxes([{"box": [0, 0, 100, 100], "score": 0.9}, {"box": [5, 5, 98, 98], "score": 0.7}, {"box": [200, 200, 300, 300], "score": 0.8}], iou_thresh=0.4)
    assert len(kept) == 2
    assert len(HARD_FP_STRESS_PROMPTS) >= 25


def test_vllm_judge_continuous_batch_and_forced_think_close() -> None:
    from lucia_flow_exp.chicken_run.audit_v2 import AuditV2VLLMJudge

    class _FakeProc:
        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True):
            n_img = sum(1 for c in msgs[0]["content"] if c["type"] == "image")
            txt = [c["text"] for c in msgs[0]["content"] if c["type"] == "text"][0]
            tail = "<think>\n" if enable_thinking else ""
            return f"<{n_img}IMG> {txt[:40]} {tail}"

    class _OutItem:
        def __init__(self, text: str) -> None:
            self.outputs = [type("O", (), {"text": text})()]

    class _FakeLLM:
        def __init__(self) -> None:
            self.calls = []

        def generate(self, reqs, sampling_params=None, use_tqdm=False):
            self.calls.append((reqs, sampling_params))
            call_idx = len(self.calls)
            if call_idx == 1:
                # Tile 0 finishes cleanly; Tile 1 hits think cap mid-thought; Tile 2 hits think cap and will fail Phase 2
                return [
                    _OutItem('clean hand</think>\n{"anatomy_score": 0.95, "prompt_adherence_score": 0.95}'),
                    _OutItem("Checking Image 2 upper body: extra 3rd arm clearly visible near elbow"),
                    _OutItem("Still thinking endlessly..."),
                ]
            if call_idx == 2:
                # Phase 2 forced `</think>\n{` continuations for tiles 1 and 2
                return [
                    _OutItem('"anatomy_score": 0.15, "extra_limb_detected": true}'),
                    _OutItem("garbage non-json"),
                ]
            # Phase 3 batched direct JSON fallback for tile 2
            return [_OutItem('{"anatomy_score": 0.40, "prompt_adherence_score": 0.50}')]

    fake_llm = _FakeLLM()
    judge = AuditV2VLLMJudge(
        model_id="Qwen/Qwen3.5-27B-FP8",
        enable_thinking=True,
        llm_override=fake_llm,
        processor_override=_FakeProc(),
    )
    im1 = Image.new("RGB", (64, 64), (10, 20, 30))
    im2 = Image.new("RGB", (64, 64), (40, 50, 60))
    im3 = Image.new("RGB", (64, 64), (70, 80, 90))
    outs = judge.ask_batch_multiview_json(
        [[im1], [im1, im2], [im1, im2, im3]],
        ["p0", "p1", "p2"],
        batch_size=3,
    )
    assert len(outs) == 3
    assert outs[0]["anatomy_score"] == 0.95 and not outs[0].get("_forced_think_close")
    assert outs[1]["anatomy_score"] == 0.15 and outs[1].get("_forced_think_close") is True
    assert "3rd arm" in outs[1].get("_thought", "")
    assert outs[2]["anatomy_score"] == 0.40 and outs[2].get("_retry_direct_json") is True
    # Check multi_modal_data single-image vs multi-image list packing
    c1_reqs = fake_llm.calls[0][0]
    assert isinstance(c1_reqs[0]["multi_modal_data"]["image"], Image.Image)
    assert isinstance(c1_reqs[1]["multi_modal_data"]["image"], list) and len(c1_reqs[1]["multi_modal_data"]["image"]) == 2
    assert isinstance(c1_reqs[2]["multi_modal_data"]["image"], list) and len(c1_reqs[2]["multi_modal_data"]["image"]) == 3
    # Phase 2 prompt must close </think>\n{ without duplicating <think>
    c2_reqs = fake_llm.calls[1][0]
    assert c2_reqs[0]["prompt"].endswith("\n</think>\n{")
    assert c2_reqs[0]["prompt"].count("<think>") == 1

