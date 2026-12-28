"""CPU unit tests for pure-CC0 real hands & macro hand-crop miner (`mine_real_cc0_hands_and_crops.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_EXP_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_EXP_ROOT / "src"), str(_EXP_ROOT / "scripts"), str(_EXP_ROOT / "scripts" / "v21_traits")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mine_real_cc0_hands_and_crops as hm


def test_border_and_sharpness_gates() -> None:
    rng = np.random.default_rng(7)
    clean_arr = rng.integers(30, 220, size=(512, 512, 3), dtype=np.uint8)
    clean_im = Image.fromarray(clean_arr, mode="RGB")
    assert hm.has_solid_border_or_letterbox(clean_im) is False
    assert hm.laplacian_sharpness(clean_im) > 20.0

    # Black letterbox top & bottom -> MUST reject
    lb_arr = clean_arr.copy()
    lb_arr[:30, :, :] = 0
    lb_arr[-30:, :, :] = 0
    assert hm.has_solid_border_or_letterbox(Image.fromarray(lb_arr, mode="RGB")) is True

    # White photo frame left & right -> MUST reject
    fr_arr = clean_arr.copy()
    fr_arr[:, :30, :] = 255
    fr_arr[:, -30:, :] = 255
    assert hm.has_solid_border_or_letterbox(Image.fromarray(fr_arr, mode="RGB")) is True

    # Flat blurry image -> sharpness ~0
    blur_im = Image.fromarray(np.full((512, 512, 3), 120, dtype=np.uint8), mode="RGB")
    assert hm.laplacian_sharpness(blur_im) < 1.0


def test_macro_hand_crop_box_context_and_merging() -> None:
    # Single hand with span 160px -> 3.2x = 512px square, wrist-biased, inside bounds
    box = hm.compute_macro_hand_crop_box([[400, 300, 560, 440]], [[420, 460]], 1200, 900)
    assert box is not None
    x0, y0, x1, y1 = box
    assert (x1 - x0) == (y1 - y0) == 512
    assert 0 <= x0 < x1 <= 1200 and 0 <= y0 < y1 <= 900
    # Hand bbox stays strictly inside crop
    assert x0 <= 400 and x1 >= 560 and y0 <= 300 and y1 >= 440

    # Two nearby hands -> merged into a single larger macro crop
    box2 = hm.compute_macro_hand_crop_box(
        [[400, 300, 540, 440], [560, 310, 700, 450]],
        [[420, 460], [680, 470]],
        1400, 1000,
    )
    assert box2 is not None
    assert (box2[2] - box2[0]) >= 600
    assert box2[0] <= 400 and box2[2] >= 700

    # Too small image (< min_crop_px) -> rejected cleanly
    assert hm.compute_macro_hand_crop_box([[100, 100, 220, 220]], [[120, 220]], 384, 384) is None


def test_wikimedia_strict_cc0_firewall() -> None:
    ok, _ = hm.is_wikimedia_strict_cc0({
        "LicenseShortName": {"value": "CC0"},
        "LicenseUrl": {"value": "http://creativecommons.org/publicdomain/zero/1.0/deed.en"},
    })
    assert ok is True

    ok_exact, _ = hm.is_wikimedia_strict_cc0({
        "LicenseShortName": {"value": "CC0"},
        "LicenseUrl": {"value": "https://creativecommons.org/publicdomain/zero/1.0/"},
    })
    assert ok_exact is True

    # Must HARD-REJECT CC-BY, CC-BY-SA, Public domain mark, and personality-rights restrictions!
    for bad in [
        {"LicenseShortName": {"value": "CC BY 4.0"}, "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0"}},
        {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"}},
        {"LicenseShortName": {"value": "Public domain"}, "LicenseUrl": {"value": "https://creativecommons.org/publicdomain/mark/1.0/"}},
        {"LicenseShortName": {"value": "CC0"}, "LicenseUrl": {"value": "https://creativecommons.org/publicdomain/zero/1.0/"}, "Restrictions": {"value": "personality rights"}},
    ]:
        passed, _ = hm.is_wikimedia_strict_cc0(bad)
        assert passed is False, f"Should have rejected {bad}"
