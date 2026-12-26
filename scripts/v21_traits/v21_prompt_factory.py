"""Deterministic Pure Apache-2.0 `chicken-run-v2.1` Trait Prompt Factory (`32,000` Clean-Room Targets).

Generates structured, diverse, Age-23+ Adult-Floor synthesis manifests directly aligned to the
Phase 0 Visual-Audited weaknesses and our `TraitConditioningTrie`:
  1. `v21_synth_hands_apache`          (12,000 target | +25% headroom -> 15,000 raw candidates)
     - 8 canonical hand states x 3 domains (Photo 5,500 / 3D 2,500 / Anime 4,000) x 7 demographics
     - Framed explicitly so hands occupy >= 9 DiT patch tokens (>= 48x48 px at 1024px)
  2. `v21_synth_race_mst_light_apache` (6,000 target  | +20% headroom -> 7,200 raw candidates)
     - Explicit lighting-invariant warm/cool pairs anchoring pale MST 1-2 Caucasian, deep MST 8-10
       Black women & men, distinct South Asian, Middle Eastern, Hispanic, Indigenous/Mixed, E.Asian
  3. `v21_synth_niche_ocr_apache`      (6,000 target  | +25% headroom -> 7,500 raw candidates)
     - Exact 6 Phase 0 blind spots (`vitiligo`, `heterochromia`, `facial_scar`, `sleeve_tattoo`,
       `bionic_prosthetic` + `manual_wheelchair` with intact 2-leg anatomy, and crisp `1-3` word OCR)
  4. `v21_synth_multi_entity_apache`   (8,000 target  | +25% headroom -> 10,000 raw candidates)
     - `cross_pose_interaction`, exact counterfactual `color_garment_prop_swap` A/B pairs,
       `race_contrast` anti-bleed pairs, and `3-entity` RGB / human+pet+prop scenes
"""
from __future__ import annotations

import dataclasses
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

# Native 1024px multi-aspect buckets matching Stage 3 (`BUCKETS_1024`)
BUCKETS_SQ = (1024, 1024)
BUCKETS_PORTRAIT = [(896, 1152), (768, 1280)]
BUCKETS_LANDSCAPE = [(1152, 896), (1280, 768)]
BUCKETS_ALL = [(1024, 1024), (1152, 896), (896, 1152), (1280, 768), (768, 1280)]

# Strictly Age-23+ Adult Floor demographic profiles (key, label, mst_range, ita_range, descriptors)
DEMOGRAPHICS: Tuple[Tuple[str, str, Tuple[int, int], Tuple[float, float], Tuple[str, ...]], ...] = (
    (
        "caucasian_fair", "Caucasian/European", (1, 3), (28.0, 90.0),
        (
            "27-year-old Caucasian Northern European woman with very fair porcelain pale skin, rosy cheeks, and wavy blonde hair",
            "32-year-old Caucasian European man with very fair pale skin, hazel eyes, light stubble, and light brown hair",
            "29-year-old Caucasian Irish woman with very fair pale skin, light freckles, green eyes, and copper-red hair",
            "44-year-old Caucasian European man with fair pale skin, blue eyes, and short sandy brown hair",
            "68-year-old Caucasian woman with fair pale age-textured skin and soft silver-white hair",
        ),
    ),
    (
        "black_deep", "Black/African", (8, 10), (-90.0, 12.0),
        (
            "28-year-old Black West African woman with rich deep dark ebony brown skin and neat black box braids",
            "31-year-old Black African man with deep dark brown skin, closely cropped hair, and a neat short beard",
            "26-year-old Black woman with deep dark brown skin, natural voluminous 4C afro hair, and warm brown eyes",
            "38-year-old Black woman with luminous deep dark brown skin and shoulder-length locs",
            "66-year-old Black man with deep dark brown skin, silver-flecked beard, and warm expression",
        ),
    ),
    (
        "south_asian", "South Asian/Indian", (5, 8), (-20.0, 32.0),
        (
            "28-year-old South Asian Indian woman with warm medium-brown skin, dark expressive eyes, and thick dark wavy hair",
            "33-year-old South Asian Indian man with rich golden-brown skin, dark brown eyes, and a trimmed black beard",
            "26-year-old South Asian Tamil woman with rich deep brown skin and sleek braided black hair",
            "41-year-old South Asian man with medium-brown skin, glasses, and short black hair",
        ),
    ),
    (
        "middle_eastern", "Middle Eastern/North African", (3, 6), (10.0, 50.0),
        (
            "29-year-old Middle Eastern Levantine woman with warm olive skin, defined dark eyebrows, and dark wavy hair",
            "34-year-old Middle Eastern man with warm olive-tan skin, thick dark hair, and a neatly groomed beard",
            "27-year-old North African Moroccan woman with warm olive skin, hazel eyes, and dark curly hair",
            "42-year-old Middle Eastern Persian man with olive skin and salt-and-pepper beard",
        ),
    ),
    (
        "hispanic_latino", "Hispanic/Latino", (3, 6), (8.0, 48.0),
        (
            "28-year-old Hispanic Latina woman with warm olive-tan skin and wavy chestnut brown hair",
            "31-year-old Hispanic Latino man with warm tan brown skin, dark hair, and light stubble",
            "35-year-old Mexican woman with warm golden-tan skin, warm brown eyes, and long dark hair",
            "29-year-old Afro-Latino man with warm brown skin and short curly black hair",
        ),
    ),
    (
        "indigenous_mixed", "Indigenous/Mixed", (4, 7), (-5.0, 42.0),
        (
            "29-year-old Indigenous Native American woman with warm copper-tan skin, high cheekbones, and straight black hair",
            "30-year-old Mixed-race Black and Caucasian man with warm medium-brown skin, hazel eyes, and curly dark brown hair",
            "27-year-old Mixed-race East Asian and European woman with light warm skin and dark wavy hair",
            "36-year-old Indigenous Andean man with warm bronze-tan skin and dark straight hair",
        ),
    ),
    (
        "east_asian", "East Asian", (2, 4), (20.0, 62.0),
        (
            "27-year-old East Asian Japanese woman with smooth light ivory skin and straight shoulder-length black hair",
            "30-year-old East Asian Korean man with light warm skin and neatly styled dark black hair",
            "34-year-old East Asian Chinese woman with fair light skin and hair in a neat low bun",
            "65-year-old East Asian man with light weathered skin, glasses, and silver-streaked hair",
        ),
    ),
)

LIGHTING_MODES: Tuple[Tuple[str, str], ...] = (
    ("warm_golden", "bathed in warm golden-hour late afternoon sunlight while preserving true natural intrinsic skin color without orange tint"),
    ("cool_overcast", "illuminated by soft cool overcast northern daylight with neutral true-to-life skin reflectance"),
    ("studio_neutral", "lit by balanced neutral 5500K studio softbox daylight showing crisp natural skin texture"),
    ("window_indoor", "lit by soft directional natural daylight from a large side window in a clean modern interior"),
)

OUTFITS: Tuple[str, ...] = (
    "a heather-gray knit sweater",
    "a crisp white linen button-down shirt",
    "a forest-green wool coat",
    "a slate-blue cotton overshirt",
    "a navy denim jacket over a cream tee",
    "a warm charcoal cardigan",
    "a mustard-yellow knit crewneck",
    "a terracotta linen blouse",
    "an olive utility field jacket",
    "a tailored charcoal blazer",
)

ENVIRONMENTS: Tuple[str, ...] = (
    "in a softly blurred sunlit city park",
    "in a clean sunlit studio with neutral stone wall",
    "inside a warm wooden artisan cafe beside a bright window",
    "on a quiet cobblestone European street in daylight",
    "inside a bright Scandinavian workshop with oak shelves",
    "on a sunny botanical garden courtyard terrace",
    "in a cozy sunlit library lined with wooden bookshelves",
    "along a breezy sunlit coastal boardwalk",
)

OCR_WORDS_SHORT: Tuple[str, ...] = (
    "OPEN", "CAFE", "BOOKS", "COFFEE", "BAKERY", "MARKET", "HOTEL", "EXIT", "STOP", "FRESH",
    "STUDIO", "TEA", "PIZZA", "FLOWERS", "GARDEN", "MUSIC", "CINEMA", "HARBOR", "GALLERY", "FARM",
    "FRESH BREAD", "NIGHT OWL", "SUNRISE CAFE", "BOOK SHOP", "GREEN TEA", "ROAST COFFEE",
    "COLD BREW", "LOCAL HONEY", "OPEN DAILY", "ART STUDIO", "CITY PARK", "HARBOR WALK",
    "HOT RAMEN", "FRESH FRUIT", "JAZZ CLUB", "OLD TOWN", "CORNER DELI", "MAIN STREET",
)


@dataclass
class V21SynthPromptItem:
    sample_id: str
    split: str
    pool_model: str        # "z_turbo_photo" | "z_anime_clear" | "z_anime_distill8"
    trie_pillar: str
    trie_leaf: str
    domain: str            # "photo" | "anime" | "3d"
    width: int
    height: int
    seed: int
    prompt: str
    expected_people: int = 1
    expected_ocr: str = ""
    demographic_key: str = ""
    target_mst_range: Tuple[int, int] = (1, 10)
    target_ita_range: Tuple[float, float] = (-90.0, 90.0)
    lighting_key: str = ""
    entity_a_spec: str = ""
    entity_b_spec: str = ""
    complexity_tier: int = 2
    pair_group: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _det_seed(tag: str, base_seed: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def build_v21_synth_hands_plan(n_candidates: int = 15000, base_seed: int = 21100) -> List[V21SynthPromptItem]:
    """15,000 candidates (-> 12,000 QC-gated clean hands across 8 states x Photo/3D/Anime x 7 demographics)."""
    rng = random.Random(base_seed)
    hand_states: Tuple[Tuple[str, str, str, str], ...] = (
        (
            "hanging_sides",
            "standing relaxed in a full-body 3/4 portrait with both arms hanging naturally at sides, both hands clearly visible in crisp focus with five relaxed separated fingers on each hand",
            "standing full-body in a sunlit campus courtyard with both arms hanging naturally at sides, five cleanly inked relaxed fingers on each hand",
            "standing full-body in a sunlit workshop with both arms hanging naturally at sides, five clearly sculpted distinct fingers on each hand",
        ),
        (
            "open_palm",
            "smiling warmly while holding up one open hand palm-forward beside shoulder in close focus, all five distinct fingers clearly separated with natural thumb opposition and realistic knuckles",
            "waving warmly toward the viewer with one open hand raised clearly in front, all five distinct cleanly drawn fingers separated with neat thumb opposition",
            "raising one open hand palm-forward in a friendly wave, five distinct sculpted fingers cleanly separated with natural thumb opposition",
        ),
        (
            "precision_grip",
            "close-up editorial shot focusing on the right hand delicately holding a {prop_p} in a natural tripod finger grip, sharp focus on five anatomical fingers, knuckles, and fingertips",
            "medium close-up focusing on the right hand delicately pinching {prop_p} between thumb and index finger with three other fingers curled naturally, crisp anime hand linework",
            "close-up stylized 3D shot focusing on the right hand cleanly pinching {prop_p} with five anatomically distinct sculpted fingers",
        ),
        (
            "power_grasp",
            "medium close-up focusing on hands firmly grasping {prop_g}, four wrapped fingers and opposable thumb gripping cleanly around the handle with sharp knuckle detail",
            "dynamic anime medium shot focusing on hands firmly gripping {prop_g} with cleanly drawn wrapped fingers, thumbs, and knuckles",
            "clean 3D character render focusing on hands firmly wrapping around {prop_g} with five distinct sculpted fingers gripping tightly",
        ),
        (
            "gesture_peace_point_thumb",
            "smiling warmly while making a clear {gest} gesture held near chest in razor-sharp focus, showing accurate extended and neatly curled fingers with natural five-finger anatomy",
            "making a crisp expressive {gest} gesture held clearly in foreground with clean anime linework and exact five-finger anatomy",
            "giving a clear cheerful {gest} hand gesture prominently in focus with exact five sculpted fingers",
        ),
        (
            "two_hand_action",
            "angled medium close-up showing BOTH left and right hands clearly in focus {two_act}, ten distinct anatomically accurate fingers with natural joint flexion",
            "warm anime slice-of-life close-up showing BOTH hands clearly {two_act}, crisp ten-finger linework and clean object contact",
            "detailed 3D stylized render showing BOTH hands clearly {two_act} with crisp sculpted ten-finger anatomy",
        ),
        (
            "hand_on_face",
            "sharp 85mm close-up portrait gently {face_act} with one hand in crisp focus, showing five distinct natural slender fingers without distortion",
            "high-detail anime close-up portrait gently {face_act} with one neatly drawn five-fingered hand",
            "polished 3D animated close-up portrait gently {face_act} with one cleanly sculpted five-fingered hand",
        ),
        (
            "foreshortened_reach",
            "dynamic 35mm medium shot reaching one open hand forward toward the camera offering a helping hand, sharp focus on five foreshortened distinct fingers and palm",
            "dynamic anime medium shot reaching an open five-fingered hand forward toward the viewer, crisp foreshortened hand perspective",
            "dynamic stylized 3D render reaching one open five-fingered hand forward toward the lens, crisp foreshortened sculpted fingers",
        ),
    )
    props_pinch = ("a brass fountain pen writing in an open notebook", "a porcelain teacup handle", "wooden chopsticks lifting a dumpling", "a fine watercolor paintbrush", "a sewing needle and thread", "a small glass medicine dropper", "a ripe red cherry by the stem", "a silver key unlocking a wooden door")
    props_grasp = ("the wooden neck of an acoustic guitar fretting a chord", "a thick ceramic coffee mug handle", "the oak handle of a steel carpenter hammer", "a woven leather tote bag strap", "a wrapped wooden kendo shinai hilt", "the handlebars of a vintage city bicycle", "a cast-iron skillet handle", "a wooden garden trowel")
    gestures = ("two-finger peace V-sign", "index finger pointing decisively upward", "enthusiastic thumbs-up with four curled fingers", "open five-finger wave", "OK thumb-and-index circle with three raised fingers", "counting three raised fingers")
    two_acts = ("arched naturally playing black and white grand piano keys", "pouring hot tea from a ceramic teapot into a stoneware cup", "typing neatly over a mechanical keyboard on a sunlit desk", "kneading artisan bread dough on a floured wooden board", "tying a canvas apron bow cleanly", "holding open a hardcover novel with thumbs resting on the pages", "folding crisp origami paper on an oak table", "strumming and fretting an acoustic wooden guitar")
    face_acts = ("adjusting thin wire-rimmed eyeglasses on the nose bridge", "resting the chin lightly on folded fingers", "tucking a lock of hair behind the ear", "shielding the eyes gently from bright afternoon sunlight")

    # Domain distribution: 46% photo (z_turbo_photo), 21% 3d (z_turbo_photo), 33% anime (50/50 z_anime_clear & z_anime_distill8)
    out: List[V21SynthPromptItem] = []
    for i in range(n_candidates):
        st_key, tpl_p, tpl_a, tpl_3d = hand_states[i % len(hand_states)]
        demo_key, _, mst_rng, ita_rng, demo_descs = DEMOGRAPHICS[(i // len(hand_states)) % len(DEMOGRAPHICS)]
        subj = rng.choice(demo_descs)
        outfit = rng.choice(OUTFITS)
        env = rng.choice(ENVIRONMENTS)
        l_key, l_desc = rng.choice(LIGHTING_MODES)

        u_dom = (i % 100) / 100.0
        if u_dom < 0.46:
            dom, pool = "photo", "z_turbo_photo"
            act = tpl_p
            prefix = f"Sharp candid editorial photograph of a {subj} wearing {outfit} {env}, "
            suffix = f", {l_desc}, crisp natural skin texture and sharp focus on hands."
        elif u_dom < 0.67:
            dom, pool = "3d", "z_turbo_photo"
            act = tpl_3d
            prefix = f"Polished stylized 3D PBR animated film render of a {subj} wearing {outfit} {env}, "
            suffix = ", clean studio subsurface lighting, sharp sculpted five-finger hand anatomy."
        else:
            dom = "anime"
            pool = "z_anime_clear" if (i % 2 == 0) else "z_anime_distill8"
            act = tpl_a
            prefix = f"1person, adult, high-detail modern cel-shaded anime illustration of a {subj} wearing {outfit} {env}, "
            suffix = ", crisp clean ink linework, exact five fingers per visible hand, zero fused fingers."

        act_fmt = act.format(
            prop_p=rng.choice(props_pinch),
            prop_g=rng.choice(props_grasp),
            gest=rng.choice(gestures),
            two_act=rng.choice(two_acts),
            face_act=rng.choice(face_acts),
        )
        if st_key == "hanging_sides":
            w, h = rng.choice([(768, 1280), (896, 1152)])
        elif st_key in ("two_hand_action", "power_grasp"):
            w, h = rng.choice([(1024, 1024), (1152, 896), (1280, 768)])
        else:
            w, h = rng.choice([(1024, 1024), (896, 1152), (1152, 896)])

        sid = f"v21h_{i:05d}_{st_key[:6]}_{dom}"
        out.append(V21SynthPromptItem(
            sample_id=sid,
            split="v21_synth_hands_apache",
            pool_model=pool,
            trie_pillar="hands",
            trie_leaf=st_key,
            domain=dom,
            width=w,
            height=h,
            seed=_det_seed(sid, base_seed),
            prompt=prefix + act_fmt + suffix,
            expected_people=1,
            demographic_key=demo_key,
            target_mst_range=mst_rng,
            target_ita_range=ita_rng,
            lighting_key=l_key,
            complexity_tier=3,
        ))
    return out


def build_v21_synth_race_mst_plan(n_candidates: int = 7200, base_seed: int = 21200) -> List[V21SynthPromptItem]:
    """7,200 candidates (-> 6,000 QC-gated lighting-invariant 7-demographic MST 1-10 portraits)."""
    rng = random.Random(base_seed)
    # Extra weight on exact Phase 0 weak poles: Caucasian pale MST 1-2, South Asian, Middle Eastern, Black deep women
    weighted_demos = [
        ("caucasian_fair", 0.24),
        ("south_asian", 0.19),
        ("middle_eastern", 0.19),
        ("black_deep", 0.15),
        ("hispanic_latino", 0.10),
        ("indigenous_mixed", 0.08),
        ("east_asian", 0.05),
    ]
    demo_by_key = {d[0]: d for d in DEMOGRAPHICS}
    expressions = ("calm neutral expression", "gentle genuine smile", "thoughtful relaxed expression", "warm candid smile", "focused natural gaze")
    framings = ("85mm close-up head-and-shoulders documentary portrait", "50mm chest-up editorial portrait", "natural three-quarter candid portrait")

    # Build explicit matched warm/cool pairs so the model learns optics-invariant intrinsic skin reflectance!
    out: List[V21SynthPromptItem] = []
    n_pairs = n_candidates // 2
    keys = [k for k, _ in weighted_demos]
    probs = [p for _, p in weighted_demos]
    for pi in range(n_pairs):
        dkey = rng.choices(keys, weights=probs, k=1)[0]
        _, _, mst_rng, ita_rng, descs = demo_by_key[dkey]
        # Boost Black women specifically (Phase 0 showed Black men hit MST 8-9 while Black women drifted lighter!)
        if dkey == "black_deep" and rng.random() < 0.70:
            subj = rng.choice([d for d in descs if "woman" in d])
        else:
            subj = rng.choice(descs)
        outfit = rng.choice(OUTFITS)
        expr = rng.choice(expressions)
        frame = rng.choice(framings)
        w, h = rng.choice([(1024, 1024), (896, 1152)])
        dom = "photo" if (pi % 10 != 0) else "3d"
        pool = "z_turbo_photo"
        pair_tag = f"v21r_p{pi:05d}_{dkey[:6]}"
        base_p_seed = _det_seed(pair_tag, base_seed)
        light_pair = (LIGHTING_MODES[0], LIGHTING_MODES[1]) if (pi % 2 == 0) else (LIGHTING_MODES[2], LIGHTING_MODES[3])
        for li, (l_key, l_desc) in enumerate(light_pair):
            sid = f"{pair_tag}_{l_key[:4]}"
            if dom == "photo":
                pr = f"Crisp {frame} photograph of a {subj} wearing {outfit}, facing camera with a {expr}, {l_desc}, realistic pores and authentic true-to-life skin tone."
            else:
                pr = f"Polished stylized 3D animated character portrait of a {subj} wearing {outfit}, {expr}, {l_desc}, faithful skin reflectance."
            out.append(V21SynthPromptItem(
                sample_id=sid,
                split="v21_synth_race_mst_light_apache",
                pool_model=pool,
                trie_pillar="race_mst_lighting",
                trie_leaf=dkey,
                domain=dom,
                width=w,
                height=h,
                seed=base_p_seed + li,
                prompt=pr,
                expected_people=1,
                demographic_key=dkey,
                target_mst_range=mst_rng,
                target_ita_range=ita_rng,
                lighting_key=l_key,
                complexity_tier=2,
                pair_group=pair_tag,
            ))
    return out


def build_v21_synth_niche_ocr_plan(n_candidates: int = 7500, base_seed: int = 21300) -> List[V21SynthPromptItem]:
    """7,500 candidates (-> 6,000 QC-gated exact Phase 0 niche blind spots + RapidOCR short signage)."""
    rng = random.Random(base_seed)
    niche_buckets = [
        ("vitiligo", 1200),
        ("heterochromia", 1200),
        ("facial_scar", 1050),
        ("sleeve_tattoo", 1050),
        ("bionic_prosthetic", 550),
        ("manual_wheelchair", 550),
        ("bare_ocr_sign", 1900),
    ]
    ocr_surfaces = (
        ("glowing warm coral-red neon glass window sign hanging inside a cozy cafe window at twilight clearly spelling \"{txt}\"", "photo"),
        ("hand-painted dark forest-green wooden storefront signboard with crisp gold serif uppercase letters reading \"{txt}\"", "photo"),
        ("weathered cedar coastal wooden trail signpost with bold routed white uppercase letters reading \"{txt}\"", "photo"),
        ("matte charcoal sidewalk A-frame chalkboard outside a sunlit bakery with neat crisp white chalk letters reading \"{txt}\"", "photo"),
        ("minimalist linen-bound hardcover book resting on an oak desk with crisp gold-foiled title lettering reading \"{txt}\"", "photo"),
        ("speckled cream ceramic coffee mug on a sunlit wooden cafe table with bold dark navy printed lettering reading \"{txt}\"", "photo"),
        ("vintage mid-century screenprinted concert poster with bold clean uppercase display typography reading \"{txt}\"", "photo"),
        ("clean 2D cartoon street storefront awning banner with crisp black ink hand-lettered text reading \"{txt}\"", "anime"),
    )
    eye_pairs = (
        "her left iris is bright icy blue and her right iris is warm golden amber",
        "her left iris is vivid emerald green and her right iris is deep dark chocolate brown",
        "his left iris is pale ice blue and his right iris is warm hazel-brown",
        "her left iris is bright golden amber and her right iris is cool slate blue",
    )

    out: List[V21SynthPromptItem] = []
    idx = 0
    for leaf, count in niche_buckets:
        for j in range(count):
            dkey, _, mst_rng, ita_rng, descs = DEMOGRAPHICS[(idx + j) % len(DEMOGRAPHICS)]
            subj = rng.choice(descs)
            outfit = rng.choice(OUTFITS)
            env = rng.choice(ENVIRONMENTS)
            l_key, l_desc = rng.choice(LIGHTING_MODES)
            w, h = (1024, 1024)
            dom, pool, exp_ocr, exp_p = "photo", "z_turbo_photo", "", 1

            if leaf == "vitiligo":
                # Focus across dark/medium/olive skin where vitiligo contrast is unmistakable!
                if j % 3 != 0:
                    dkey, _, mst_rng, ita_rng, descs = DEMOGRAPHICS[rng.choice([1, 2, 3, 4, 5])]
                    subj = rng.choice(descs)
                loc = rng.choice(("across her left cheek, forehead, and eye area", "across cheeks, chin, and around the mouth", "across the bridge of the nose, left temple, and neck", "across cheeks and visible hands"))
                pr = f"Sharp 85mm close-up documentary portrait photograph of a {subj} wearing {outfit}, featuring natural clearly defined high-contrast pale depigmented vitiligo skin patches {loc}, authentic natural skin pores and crisp pigmentation boundaries, {l_desc}."
            elif leaf == "heterochromia":
                ep = rng.choice(eye_pairs)
                dom = "anime" if (j % 5 == 0) else "photo"
                pool = "z_anime_clear" if dom == "anime" else "z_turbo_photo"
                if dom == "photo":
                    pr = f"Extreme tight close-up 100mm studio beauty portrait photograph of a {subj} facing straight into the lens with unmistakable natural complete heterochromia: {ep}, zero heavy eyeshadow, razor-sharp natural iris fiber detail, soft studio catchlights."
                else:
                    pr = f"1person, close-up anime face portrait of a {subj} looking straight ahead with unmistakable complete heterochromia: {ep}, crisp sharp anime irises, clean lineart."
            elif leaf == "facial_scar":
                sloc = rng.choice(("a distinct healed diagonal scar cutting through the left eyebrow and down the left cheek", "a realistic pale healed vertical scar across the right cheekbone", "a subtle weathered healed scar along the jawline and lower cheek"))
                pr = f"Gritty sharp 85mm close-up documentary portrait photograph of a {subj} wearing {outfit} {env}, with {sloc}, realistic skin texture, {l_desc}."
            elif leaf == "sleeve_tattoo":
                style = rng.choice(("intricate black-and-grey botanical floral sleeve tattoo", "detailed geometric compass and linework sleeve tattoo", "traditional Japanese wave and koi full-arm sleeve tattoo", "fine-line astronomical constellation forearm-to-shoulder sleeve tattoo"))
                pr = f"Crisp daylight documentary portrait photograph of a {subj} wearing a sleeveless black cotton tank top {env}, displaying a {style} inked directly onto the skin covering the entire exposed arm from shoulder to wrist, anatomically intact arms and hands, natural skin texture."
            elif leaf == "bionic_prosthetic":
                side = rng.choice(("left forearm and mechanical bionic hand", "right lower leg and carbon-fiber running blade"))
                w, h = rng.choice([(1024, 1024), (896, 1152)])
                pr = f"Sharp daylight full-body athletic documentary photograph of a {subj} in fitted sportswear outdoors {env}, clearly wearing a sleek matte-carbon bionic prosthetic {side}, anatomically intact full body with two clear legs and two clear arms, natural motion."
            elif leaf == "manual_wheelchair":
                w, h = rng.choice([(1024, 1024), (1152, 896)])
                pr = f"Crisp full-body daylight documentary photograph of a {subj} wearing {outfit}, seated comfortably in a modern lightweight manual wheelchair with two large spoked wheels and footrests supporting BOTH feet cleanly on a sunlit park pathway, anatomically intact two arms and two legs."
            else:
                exp_p = 0
                exp_ocr = OCR_WORDS_SHORT[j % len(OCR_WORDS_SHORT)]
                surf_tpl, dom = ocr_surfaces[j % len(ocr_surfaces)]
                pool = "z_anime_clear" if dom == "anime" else "z_turbo_photo"
                w, h = rng.choice([(1024, 1024), (1152, 896), (1280, 768)])
                pr = f"Crisp straight-on composition featuring a {surf_tpl.format(txt=exp_ocr)}, bold sharp completely legible exact lettering with zero typos or extra garbled text."

            sid = f"v21n_{idx:05d}_{leaf[:8]}"
            out.append(V21SynthPromptItem(
                sample_id=sid,
                split="v21_synth_niche_ocr_apache",
                pool_model=pool,
                trie_pillar="niche_ocr",
                trie_leaf=leaf,
                domain=dom,
                width=w,
                height=h,
                seed=_det_seed(sid, base_seed),
                prompt=pr,
                expected_people=exp_p,
                expected_ocr=exp_ocr,
                demographic_key=(dkey if exp_p else ""),
                target_mst_range=mst_rng,
                target_ita_range=ita_rng,
                lighting_key=l_key,
                complexity_tier=3,
            ))
            idx += 1
            if idx >= n_candidates:
                return out
    return out


def build_v21_synth_multi_entity_plan(n_candidates: int = 10000, base_seed: int = 21400) -> List[V21SynthPromptItem]:
    """10,000 candidates (-> 8,000 QC-gated multi-entity arbitration + counterfactual A/B swaps)."""
    rng = random.Random(base_seed)
    swap_colors = (
        ("bright crimson-red", "royal-blue"),
        ("emerald-green", "sunny yellow"),
        ("burnt orange", "cobalt-blue"),
        ("deep burgundy", "crisp white"),
        ("mustard-yellow", "forest-green"),
        ("lavender purple", "charcoal black"),
    )
    garments = ("wool trench coat", "zip-up jacket", "knit crewneck sweater", "tailored blazer", "linen overshirt")
    held_props = ("ceramic coffee mug", "folded umbrella", "hardcover book", "canvas tote bag", "insulated thermos bottle", "small leather satchel")
    cross_poses = (
        ("sits at a wooden cafe table pouring hot tea from a white ceramic teapot", "stands beside the table holding a wooden pastry tray", "sunlit artisan cafe"),
        ("kneels down on one knee adjusting a bicycle wheel cleanly", "stands beside the bicycle handing over a silver metal wrench", "sunny suburban driveway"),
        ("stands holding a paintbrush painting on a tall wooden canvas easel", "sits calmly on a wooden studio stool posing for the portrait", "bright sunlit art studio"),
        ("stands chopping fresh green herbs on a thick oak cutting board", "stands at the stove stirring a simmering copper pot", "bright Scandinavian home kitchen"),
        ("sits on a wooden chair playing an acoustic wooden violin", "sits on a linen sofa strumming an acoustic wooden guitar", "warm sunlit living room"),
        ("sits cross-legged on a woven rug sketching in a notebook", "stands leaning against a wooden bookshelf holding a stack of books", "cozy sunlit library"),
        ("crouches beside a garden bed harvesting ripe red tomatoes into a basket", "stands watering leafy green herbs with a galvanized metal watering can", "sunny backyard vegetable garden"),
    )
    pets = ("fluffy orange tabby cat", "friendly golden retriever dog", "tricolor corgi dog", "sleek black cat")
    props_3 = ("a classic royal-blue metal street mailbox", "a bright red leather backpack", "a weathered wooden crate stenciled \"FRESH\"", "a vintage brass floor lamp", "a terracotta pot with a lush green fern")

    out: List[V21SynthPromptItem] = []
    idx = 0
    # 1) 2,500 Counterfactual A/B Swap Pairs (1,250 pairs = 2,500 rows)
    for pi in range(1250):
        c1, c2 = swap_colors[pi % len(swap_colors)]
        garm = rng.choice(garments)
        prop = rng.choice(held_props)
        d1 = DEMOGRAPHICS[pi % len(DEMOGRAPHICS)]
        d2 = DEMOGRAPHICS[(pi + 2) % len(DEMOGRAPHICS)]
        s1 = rng.choice(d1[4])
        s2 = rng.choice(d2[4])
        env = rng.choice(ENVIRONMENTS)
        dom = "anime" if (pi % 6 == 0) else "photo"
        pool = "z_anime_clear" if dom == "anime" else "z_turbo_photo"
        w, h = rng.choice([(1024, 1024), (1152, 896), (1280, 768)])
        ptag = f"v21m_swp{pi:04d}"
        bseed = _det_seed(ptag, base_seed)
        for sw_i, (la_c, la_p, rb_c, rb_p) in enumerate(((c1, c2, c2, c1), (c2, c1, c1, c2))):
            sid = f"{ptag}_{'a' if sw_i == 0 else 'b'}"
            ea = f"LEFT: {d1[1]} in {la_c} {garm} holding {la_p} {prop}"
            eb = f"RIGHT: {d2[1]} in {rb_c} {garm} holding {rb_p} {prop}"
            if dom == "photo":
                pr = (
                    f"Crisp daylight medium-full photograph of two adults standing cleanly side by side {env}: "
                    f"strictly on the left, a {s1} wearing a {la_c} {garm} holding a {la_p} {prop}; "
                    f"strictly on the right, a {s2} wearing a {rb_c} {garm} holding a {rb_p} {prop}. "
                    f"Both people are cleanly separated with exact two arms, two legs, intact five-finger hands, and zero color bleeding."
                )
            else:
                pr = (
                    f"2people, clean modern anime illustration of two adults standing side by side {env}: "
                    f"strictly on the left, a {s1} wearing a {la_c} {garm} holding a {la_p} {prop}; "
                    f"strictly on the right, a {s2} wearing a {rb_c} {garm} holding a {rb_p} {prop}, crisp lineart, zero color bleed."
                )
            out.append(V21SynthPromptItem(
                sample_id=sid, split="v21_synth_multi_entity_apache", pool_model=pool,
                trie_pillar="multi_entity", trie_leaf="color_garment_prop_swap", domain=dom,
                width=w, height=h, seed=bseed, prompt=pr, expected_people=2,
                entity_a_spec=ea, entity_b_spec=eb, complexity_tier=4, pair_group=ptag,
            ))
            idx += 1

    # 2) 3,200 Cross-Pose Interactions (Phase 0 worst S6 family: 0.392!)
    for j in range(3200):
        act_l, act_r, loc = cross_poses[j % len(cross_poses)]
        d1 = DEMOGRAPHICS[j % len(DEMOGRAPHICS)]
        d2 = DEMOGRAPHICS[(j + 3) % len(DEMOGRAPHICS)]
        s1, s2 = rng.choice(d1[4]), rng.choice(d2[4])
        o1, o2 = rng.sample(OUTFITS, 2)
        dom = "anime" if (j % 5 == 0) else "photo"
        pool = "z_anime_distill8" if dom == "anime" else "z_turbo_photo"
        w, h = rng.choice([(1152, 896), (1280, 768), (1024, 1024)])
        sid = f"v21m_xpose_{j:04d}_{dom}"
        ea = f"LEFT: {d1[1]} in {o1} who {act_l}"
        eb = f"RIGHT: {d2[1]} in {o2} who {act_r}"
        prefix = "2people, clean anime slice-of-life scene" if dom == "anime" else "Crisp candid daylight documentary photograph of two distinct adults"
        pr = (
            f"{prefix} in a {loc}: strictly on the left, a {s1} wearing {o1} {act_l}; "
            f"strictly on the right, a {s2} wearing {o2} {act_r}. "
            f"Each person clearly keeps their own pose, clothing, and object with intact two arms, two legs, and clean hands."
        )
        out.append(V21SynthPromptItem(
            sample_id=sid, split="v21_synth_multi_entity_apache", pool_model=pool,
            trie_pillar="multi_entity", trie_leaf="cross_pose_interaction", domain=dom,
            width=w, height=h, seed=_det_seed(sid, base_seed), prompt=pr, expected_people=2,
            entity_a_spec=ea, entity_b_spec=eb, complexity_tier=4,
        ))
        idx += 1

    # 3) 2,300 Paired Demographic & Anti-Bleed Contrasts (beard/no-beard, glasses/no-glasses, elderly/young, fair/deep)
    for j in range(2300):
        d1 = DEMOGRAPHICS[j % len(DEMOGRAPHICS)]
        d2 = DEMOGRAPHICS[(j + 1 + (j % 5)) % len(DEMOGRAPHICS)]
        s1, s2 = rng.choice(d1[4]), rng.choice(d2[4])
        o1, o2 = rng.sample(OUTFITS, 2)
        extra_l = "wearing round wire eyeglasses" if (j % 3 == 0) else "with no glasses"
        extra_r = "with no glasses" if (j % 3 == 0) else "wearing a clean knitted scarf"
        env = rng.choice(ENVIRONMENTS)
        w, h = rng.choice([(1024, 1024), (1152, 896)])
        sid = f"v21m_rcon_{j:04d}"
        pr = (
            f"Crisp natural daylight medium portrait photograph of two friends standing cleanly side by side {env}: "
            f"strictly on the left, a {s1} {extra_l} wearing {o1}; "
            f"strictly on the right, a {s2} {extra_r} wearing {o2}. "
            f"Preserve each person's distinct skin tone, facial hair, eyewear, and clothing with zero attribute bleed."
        )
        out.append(V21SynthPromptItem(
            sample_id=sid, split="v21_synth_multi_entity_apache", pool_model="z_turbo_photo",
            trie_pillar="multi_entity", trie_leaf="race_contrast_pair", domain="photo",
            width=w, height=h, seed=_det_seed(sid, base_seed), prompt=pr, expected_people=2,
            entity_a_spec=f"LEFT: {d1[1]} {extra_l} in {o1}",
            entity_b_spec=f"RIGHT: {d2[1]} {extra_r} in {o2}",
            complexity_tier=3,
        ))
        idx += 1

    # 4) 2,000 3-Entity Spatial Order (RGB shirts) & Human + Pet + Prop Coexistence
    rem = max(0, n_candidates - len(out))
    for j in range(rem):
        w, h = rng.choice([(1152, 896), (1280, 768), (1024, 1024)])
        if j % 2 == 0:
            # 3-person strict left-center-right primary-color row!
            d1, d2, d3 = rng.sample(DEMOGRAPHICS, 3)
            c_ord = rng.choice((("bright red", "bright green", "cobalt-blue"), ("sunny yellow", "royal-blue", "crimson-red"), ("emerald-green", "crisp white", "burnt orange")))
            sid = f"v21m_3row_{j:04d}"
            pr = (
                f"Clean daylight studio group portrait of three adult friends standing cleanly side by side in a neat horizontal row: "
                f"strictly on the left, a {rng.choice(d1[4])} in a {c_ord[0]} t-shirt; "
                f"strictly in the center, a {rng.choice(d2[4])} in a {c_ord[1]} t-shirt; "
                f"strictly on the right, a {rng.choice(d3[4])} in a {c_ord[2]} t-shirt. "
                f"Three distinct clearly separated people, exact shirt color order, zero color bleed."
            )
            out.append(V21SynthPromptItem(
                sample_id=sid, split="v21_synth_multi_entity_apache", pool_model="z_turbo_photo",
                trie_pillar="multi_entity", trie_leaf="three_entity_rgb_order", domain="photo",
                width=w, height=h, seed=_det_seed(sid, base_seed), prompt=pr, expected_people=3,
                entity_a_spec=f"LEFT: {d1[1]} in {c_ord[0]} | CENTER: {d2[1]} in {c_ord[1]}",
                entity_b_spec=f"RIGHT: {d3[1]} in {c_ord[2]}",
                complexity_tier=5,
            ))
        else:
            d1 = DEMOGRAPHICS[j % len(DEMOGRAPHICS)]
            pet = rng.choice(pets)
            prop = rng.choice(props_3)
            env = rng.choice(ENVIRONMENTS)
            sid = f"v21m_3pet_{j:04d}"
            pr = (
                f"Crisp daylight candid photograph {env}: strictly on the left, a {rng.choice(d1[4])} wearing {rng.choice(OUTFITS)} "
                f"gently petting a {pet} with both natural human hands; strictly on the right stands {prop}. "
                f"Clear anatomically distinct human face and separate intact animal body, zero merged features."
            )
            out.append(V21SynthPromptItem(
                sample_id=sid, split="v21_synth_multi_entity_apache", pool_model="z_turbo_photo",
                trie_pillar="multi_entity", trie_leaf="human_pet_prop_coexistence", domain="photo",
                width=w, height=h, seed=_det_seed(sid, base_seed), prompt=pr, expected_people=1,
                entity_a_spec=f"LEFT: {d1[1]} petting {pet}",
                entity_b_spec=f"RIGHT: {prop}",
                complexity_tier=4,
            ))
    return out[:n_candidates]


def build_v21_synth_fullbody_poses_plan(n_candidates: int = 12500, base_seed: int = 21500) -> List[V21SynthPromptItem]:
    """12,500 candidates (-> 10,000 strict integer-limb-gated full-body poses across all 13 Phase 0 failure modes)."""
    rng = random.Random(base_seed)
    pose_specs: Tuple[Tuple[str, str, str, Tuple[Tuple[int, int], ...]], ...] = (
        (
            "crouching", "photo",
            "Full-body natural daylight candid photograph of a {subj} wearing {outfit} and clean sneakers, crouching low on the balls of both feet {env} inspecting {ground_prop}, crystal-clear coherent knee flexion, exactly two intact arms and two intact legs",
            ((896, 1152), (1024, 1024)),
        ),
        (
            "low_angle_fullbody", "photo",
            "Dramatic low-angle worm's-eye full-body daylight photograph looking upward from ground level at a {subj} wearing {outfit} standing confidently on {overlook_loc} against a bright open sky, single clear head, exactly two intact arms and two intact legs",
            ((768, 1280), (896, 1152)),
        ),
        (
            "kneeling_tying", "photo",
            "Crisp outdoor full-body sports photograph of a {subj} in athletic sportswear kneeling cleanly down on one knee {track_loc} tying the laces of a running shoe with both hands, unmistakable anatomically coherent bent knee, one back knee, two legs and two arms",
            ((1024, 1024), (1152, 896)),
        ),
        (
            "midair_jump", "photo",
            "High-shutter-speed full-body dance and athletics photograph capturing a {subj} wearing fitted activewear suspended cleanly mid-air in an athletic diagonal leap {studio_loc}, arms extended gracefully, exactly two legs and two arms cleanly separated against the background",
            ((896, 1152), (1024, 1024)),
        ),
        (
            "running_stride", "photo",
            "Sharp full-body outdoor action photograph of a {subj} wearing athletic running clothes sprinting mid-stride along {track_loc}, natural opposite arm-and-leg swing, clean full body from head to running shoes, exactly two arms and two legs",
            ((1152, 896), (1024, 1024)),
        ),
        (
            "contrapposto", "photo",
            "Clean full-body head-to-toe studio and outdoor fashion photograph of a {subj} wearing {outfit} and trousers standing naturally in classic contrapposto with weight shifted onto one straight leg and the opposite knee slightly bent, one hand resting on hip, symmetric natural pelvis, two arms and two legs",
            ((768, 1280), (896, 1152)),
        ),
        (
            "seated_crosslegged", "photo",
            "Warm sunlit full-body interior photograph of a {subj} wearing {outfit} sitting comfortably cross-legged on a woven rug {indoor_loc} holding an open hardcover book in their lap, clean coherent crossed legs, two hands, and relaxed posture",
            ((1024, 1024), (896, 1152)),
        ),
        (
            "arms_crossed", "photo",
            "Sharp three-quarter portrait photograph of a {subj} wearing {outfit} standing confidently {env} with both arms neatly folded across the chest, distinct left and right elbows and hands tucked naturally without merged sleeves",
            ((896, 1152), (1024, 1024)),
        ),
        (
            "overhead_reach", "photo",
            "Natural candid full-body photograph of a {subj} wearing {outfit} standing on tiptoe reaching both arms high overhead to take {high_prop} from an upper wooden shelf {indoor_loc}, clear anatomical shoulders, exactly two raised arms and two standing legs",
            ((768, 1280), (896, 1152)),
        ),
        (
            "back_view_ots", "photo",
            "Cinematic full-body back-view over-the-shoulder daylight photograph of a {subj} wearing {outfit} walking away down {path_loc} while turning their head gently back over one shoulder to glance at the camera, natural rear posture, clean ankles and shoes, two arms and two legs",
            ((768, 1280), (896, 1152)),
        ),
        (
            "birds_eye_topdown", "photo",
            "Crisp straight-down vertical overhead bird's-eye photograph looking directly down at a {subj} wearing {outfit} working at a wooden counter {counter_act}, clean top-down perspective of head, shoulders, and exactly two arms and two hands",
            ((1024, 1024), (1152, 896)),
        ),
        (
            "reclining", "photo",
            "Relaxed sunlit full-body interior photograph of a {subj} wearing {outfit} lounging reclined sideways across a linen sofa propped up on one elbow reading a magazine, coherent torso, hips, and exactly two natural legs extending cleanly to the feet",
            ((1280, 768), (1152, 896)),
        ),
        (
            "anime_dynamic_action", "anime",
            "1person, solo, full body, dynamic high-action modern anime illustration of a {subj} in a flowing modern jacket executing a crisp spinning high kick or athletic parkour vault in a sunlit stone courtyard, razor-sharp anime linework, single head, exactly two arms and two legs",
            ((896, 1152), (1024, 1024)),
        ),
    )
    ground_props = ("ripe red tomatoes on a backyard vine", "a small blooming wildflower patch", "a vintage brass lantern on stone steps", "fresh herbs in a raised cedar planter", "a smooth river pebble beside a wooden bridge")
    overlook_locs = ("a rocky coastal overlook", "stone plaza steps beside modernist concrete arches", "a sunlit wooden pier railing", "a grassy hillside ridge trail")
    track_locs = ("on a red athletic running track", "along a sunlit coastal wooden boardwalk", "on a tree-lined park gravel path", "along a quiet sunlit riverfront promenade")
    studio_locs = ("across a sunlit hardwood dance studio with tall windows", "across a grassy sunlit park lawn", "on a sandy sunlit beach at morning tide", "in an airy bright concrete gymnastics hall")
    indoor_locs = ("in a cozy sunlit library lined with oak bookshelves", "in a bright Scandinavian living room with tall windows", "inside an artisan ceramic and woodworking studio", "in a sunny plant-filled conservatory")
    high_props = ("a linen-bound hardcover book", "a woven storage basket", "a ceramic teapot", "a folded wool blanket")
    path_locs = ("a golden autumn tree-lined park pathway", "a sunlit cobblestone European lane", "a breezy coastal wooden boardwalk", "a quiet cedar forest trail")
    counter_acts = ("pouring steamed milk into a ceramic latte cup", "chopping fresh herbs on an oak cutting board", "arranging watercolor brushes beside a sketchbook", "kneading artisan sourdough bread on a floured table")

    out: List[V21SynthPromptItem] = []
    for i in range(n_candidates):
        leaf, dom, tpl, bkts = pose_specs[i % len(pose_specs)]
        d_key, _, mst_rng, ita_rng, demo_descs = DEMOGRAPHICS[(i // len(pose_specs)) % len(DEMOGRAPHICS)]
        subj = rng.choice(demo_descs)
        outfit = rng.choice(OUTFITS)
        env = rng.choice(ENVIRONMENTS)
        l_key, l_desc = rng.choice(LIGHTING_MODES)
        w, h = rng.choice(bkts)

        if dom == "anime":
            pool = "z_anime_clear" if ((i // len(pose_specs)) % 2 == 0) else "z_anime_distill8"
        else:
            pool = "z_turbo_photo"

        pr = tpl.format(
            subj=subj,
            outfit=outfit,
            env=env,
            ground_prop=rng.choice(ground_props),
            overlook_loc=rng.choice(overlook_locs),
            track_loc=rng.choice(track_locs),
            studio_loc=rng.choice(studio_locs),
            indoor_loc=rng.choice(indoor_locs),
            high_prop=rng.choice(high_props),
            path_loc=rng.choice(path_locs),
            counter_act=rng.choice(counter_acts),
        )
        if dom == "photo":
            pr = f"{pr}, {l_desc}, natural camera optics, zero extra limbs."
        sid = f"v21p_{i:05d}_{leaf[:8]}_{dom}"
        out.append(V21SynthPromptItem(
            sample_id=sid,
            split="v21_synth_fullbody_poses_apache",
            pool_model=pool,
            trie_pillar="full_body_limbs",
            trie_leaf=leaf,
            domain=dom,
            width=w,
            height=h,
            seed=_det_seed(sid, base_seed),
            prompt=pr,
            expected_people=1,
            demographic_key=d_key,
            target_mst_range=mst_rng,
            target_ita_range=ita_rng,
            lighting_key=l_key,
            complexity_tier=3,
        ))
    return out


def build_all_v21_synth_plans(scale: float = 1.0) -> Dict[str, List[V21SynthPromptItem]]:
    return {
        "v21_synth_hands_apache": build_v21_synth_hands_plan(max(24, int(round(15000 * scale)))),
        "v21_synth_fullbody_poses_apache": build_v21_synth_fullbody_poses_plan(max(24, int(round(12500 * scale)))),
        "v21_synth_race_mst_light_apache": build_v21_synth_race_mst_plan(max(24, int(round(7200 * scale)))),
        "v21_synth_niche_ocr_apache": build_v21_synth_niche_ocr_plan(max(24, int(round(7500 * scale)))),
        "v21_synth_multi_entity_apache": build_v21_synth_multi_entity_plan(max(24, int(round(10000 * scale)))),
    }
