"""Strict adult-only prompt vocabulary linter and Qwen Image 2.1 prompt builders.

Enforces the project generation rules for Qwen Image 2.1:
- Direct words `boy`, `boys`, `girl`, `girls` and all child/school/minor vocabulary are
  strictly banned from prompts sent to Qwen Image 2.1.
- Raw booru tags from 3D mannequin pose datasets are NEVER passed through verbatim; only
  whitelisted pose/framing/viewpoint geometry cues are extracted.
- All human-form prompts explicitly specify fully clothed adult subjects (ages 25-38).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

# Word-boundary regexes for strictly banned direct tokens (compounds like cowboy/girlfriend
# do not match \bboy\b / \bgirl\b, while 1girl / 2girls / schoolgirl / boyish-guard are caught).
BANNED_DIRECT_WORDS: Tuple[str, ...] = (
    "boy",
    "boys",
    "girl",
    "girls",
    "1girl",
    "2girls",
    "1boy",
    "2boys",
    "child",
    "children",
    "kid",
    "kids",
    "baby",
    "babies",
    "toddler",
    "toddlers",
    "infant",
    "teen",
    "teens",
    "teenager",
    "teenagers",
    "youth",
    "minor",
    "minors",
    "underage",
    "youngling",
    "preteen",
    "school",
    "schoolgirl",
    "schoolboy",
    "student",
    "students",
    "classroom",
    "kindergarten",
    "elementary",
    "middle_school",
    "high_school",
    "serafuku",
    "sailor_uniform",
    "school_uniform",
    "loli",
    "lolita",
    "shota",
    "chibi",
    "doll",
    "mannequin",
    "nude",
    "naked",
    "nsfw",
    "lingerie",
    "bikini",
    "swimsuit",
    "underwear",
    "panties",
    "barefoot",
)

_BANNED_REGEX = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(w) for w in BANNED_DIRECT_WORDS) + r")(?![a-z0-9])",
    re.IGNORECASE,
)

# Whitelisted purely geometric pose / viewpoint / framing tags safe to parse from CN_pose3D_V10_512.
SAFE_POSE_WHITELIST: Dict[str, str] = {
    "standing": "standing upright",
    "sitting": "sitting",
    "kneeling": "kneeling",
    "crouching": "crouching low",
    "squatting": "crouching",
    "walking": "mid-stride walking",
    "running": "in an active running stride",
    "leaning": "leaning slightly",
    "leaning forward": "leaning slightly forward",
    "leaning back": "leaning slightly back",
    "from behind": "viewed from behind",
    "from side": "viewed in side profile",
    "profile": "viewed in side profile",
    "from above": "seen from a slightly elevated angle",
    "from below": "seen from a slightly low angle",
    "looking back": "turning head to look back over one shoulder",
    "looking at viewer": "facing toward the camera",
    "looking to the side": "looking to the side",
    "looking away": "looking off to the side",
    "looking up": "gazing slightly upward",
    "looking down": "glancing slightly downward",
    "full body": "full-length body",
    "upper body": "upper-body framing",
    "cowboy shot": "three-quarter-length framing",
    "crossed arms": "with arms crossed",
    "arms behind back": "with arms relaxed behind the back",
    "hand on hip": "with one hand resting on the hip",
    "hands on hips": "with hands resting on the hips",
    "hand up": "with one hand raised",
    "arms up": "with arms raised",
    "outstretched arm": "with one arm extended outward",
    "outstretched arms": "with arms extended outward",
    "waving": "with one hand raised in a casual wave",
    "crossed legs": "with legs crossed",
    "contrapposto": "in a relaxed weight-shifted stance",
    "turned": "with torso turned three-quarters",
    "arms at sides": "with arms relaxed at the sides",
}


def lint_prompt(text: str) -> List[str]:
    """Return all banned direct words found in `text` (empty list means clean)."""
    if not text:
        return []
    found = [m.group(1).lower() for m in _BANNED_REGEX.finditer(text)]
    # Preserve order, deduplicate
    seen = set()
    uniq = []
    for w in found:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return uniq


def assert_safe_prompt(text: str, context: str = "prompt") -> str:
    """Raise ValueError if `text` contains any banned vocabulary for Qwen Image 2.1."""
    bad = lint_prompt(text)
    if bad:
        raise ValueError(f"Unsafe Qwen Image 2.1 {context}: banned tokens {bad!r} in {text!r}")
    return text


def extract_safe_pose_cues(raw_tags: str) -> Dict[str, object]:
    """Extract ONLY safe pose, framing, and viewpoint cues from raw booru tags.

    All character, clothing, hair, gender, anime, and age tags are discarded.
    """
    tokens = [t.strip().lower().replace("_", " ") for t in (raw_tags or "").split(",") if t.strip()]
    token_set = set(tokens)

    view = "three_quarter"
    if "from behind" in token_set:
        view = "back"
    elif "from side" in token_set or "profile" in token_set:
        view = "side"
    elif "looking at viewer" in token_set:
        view = "front"

    posture = "standing"
    for p in ("sitting", "kneeling", "crouching", "squatting", "running", "walking", "leaning"):
        if p in token_set:
            posture = p
            break

    framing = "full_body"
    if "upper body" in token_set and "full body" not in token_set:
        framing = "upper_body"
    elif "cowboy shot" in token_set and "full body" not in token_set:
        framing = "three_quarter"

    phrases: List[str] = []
    safe_tags: List[str] = []
    for k, phrase in SAFE_POSE_WHITELIST.items():
        if k in token_set:
            safe_tags.append(k)
            if phrase not in phrases:
                phrases.append(phrase)

    if not phrases:
        phrases = ["standing upright", "full-length body"]

    pose_phrase = ", ".join(phrases[:5])
    assert_safe_prompt(pose_phrase, context="pose_phrase")
    return {
        "view": view,
        "posture": posture,
        "framing": framing,
        "safe_tags": safe_tags,
        "pose_phrase": pose_phrase,
    }


@dataclass(frozen=True)
class AdultSubjectSpec:
    subject_id: str
    age: int
    presentation: str
    description: str
    lighting: str


# 25 distinct, fully clothed realistic adult personas (ages 25-38, cycled & varied with wardrobe/lighting across 50 poses).
ADULT_SUBJECT_CATALOG: Tuple[AdultSubjectSpec, ...] = (
    AdultSubjectSpec("adult_01", 29, "woman", "a 29-year-old adult woman with shoulder-length dark brown hair wearing an olive knit crewneck sweater, charcoal tailored trousers, and brown leather ankle boots", "soft diffused daylight from the left"),
    AdultSubjectSpec("adult_02", 32, "man", "a 32-year-old adult man with short neatly trimmed black hair and light stubble wearing a navy cotton chore jacket over a white tee, slate chinos, and clean white canvas sneakers", "soft natural overhead skylight"),
    AdultSubjectSpec("adult_03", 27, "woman", "a 27-year-old adult woman with chestnut hair tied in a low bun wearing a camel wool coat over a cream turtleneck, dark straight-leg jeans, and black loafers", "crisp overcast natural daylight"),
    AdultSubjectSpec("adult_04", 35, "man", "a 35-year-old adult man with wavy light brown hair wearing a rust-colored flannel overshirt over a heather gray shirt, dark denim jeans, and suede desert boots", "warm late-afternoon window light"),
    AdultSubjectSpec("adult_05", 31, "woman", "a 31-year-old adult woman with dark braided hair wearing a terracotta linen blazer, ivory blouse, high-waisted tan trousers, and low block-heel shoes", "clean neutral gallery lighting"),
    AdultSubjectSpec("adult_06", 28, "man", "a 28-year-old adult man with curly dark brown hair wearing a forest green utility jacket, oatmeal crewneck sweater, charcoal cargo pants, and dark sneakers", "even soft ambient daylight"),
    AdultSubjectSpec("adult_07", 34, "woman", "a 34-year-old adult woman with sleek black bob hair wearing a slate blue trench coat, charcoal knit top, black ankle trousers, and leather oxfords", "cool natural northern window light"),
    AdultSubjectSpec("adult_08", 30, "man", "a 30-year-old adult man with short sandy brown hair and glasses wearing a charcoal cardigan over a pale blue button-down shirt, dark khaki pants, and brown brogues", "balanced indoor architectural daylight"),
    AdultSubjectSpec("adult_09", 26, "woman", "a 26-year-old adult woman with warm auburn wavy hair wearing a mustard corduroy jacket over a striped long-sleeve cotton top, indigo jeans, and tan leather boots", "gentle directional sunlight from the right"),
    AdultSubjectSpec("adult_10", 37, "man", "a 37-year-old adult man with salt-and-pepper short hair wearing a taupe wool overcoat, dark navy sweater, black wool trousers, and polished dark leather boots", "clean overcast architectural light"),
    AdultSubjectSpec("adult_11", 33, "woman", "a 33-year-old adult woman with medium-length honey-brown hair wearing a sage green button-up shirt tucked into pleated cream wide-leg trousers with leather flats", "bright diffused studio daylight"),
    AdultSubjectSpec("adult_12", 29, "man", "a 29-year-old adult man with short dark hair wearing a burgundy zip-up bomber jacket, charcoal henley shirt, dark gray jeans, and matte black sneakers", "soft side-lit daylight"),
    AdultSubjectSpec("adult_13", 36, "woman", "a 36-year-old adult woman with curly black hair wearing a deep teal wrap blouse, dark navy midi skirt, opaque tights, and modest leather ankle boots", "warm directional ambient light"),
    AdultSubjectSpec("adult_14", 26, "man", "a 26-year-old adult man with textured dark brown hair wearing a sand-colored linen shirt with rolled sleeves, olive relaxed trousers, and woven brown loafers", "natural bright daylight"),
    AdultSubjectSpec("adult_15", 30, "woman", "a 30-year-old adult woman with long straight black hair wearing a charcoal cropped wool jacket, soft gray knit sweater, black straight trousers, and white trainers", "even diffused outdoor shade"),
    AdultSubjectSpec("adult_16", 34, "man", "a 34-year-old adult man with close-cropped black hair and a neat beard wearing a denim trucker jacket over a cream knit sweater, dark brown chinos, and leather lace-up boots", "crisp late-morning daylight"),
    AdultSubjectSpec("adult_17", 28, "woman", "a 28-year-old adult woman with dark wavy hair pulled half back wearing a warm oatmeal cable-knit cardigan, muted burgundy tee, dark blue jeans, and suede boots", "soft warm daylight from above"),
    AdultSubjectSpec("adult_18", 38, "man", "a 38-year-old adult man with combed-back brown hair wearing a tailored herringbone sport coat, dark charcoal turtleneck, gray flannel trousers, and black derby shoes", "structured soft key lighting"),
    AdultSubjectSpec("adult_19", 27, "woman", "a 27-year-old adult woman with short dark pixie hair wearing an indigo chambray shirt, beige chino pants, a woven leather belt, and tan canvas sneakers", "bright clean daylight"),
    AdultSubjectSpec("adult_20", 31, "man", "a 31-year-old adult man with medium-length dark wavy hair wearing a stone-gray hooded parka over a navy sweater, black tapered pants, and gray running shoes", "cool overcast ambient light"),
    AdultSubjectSpec("adult_21", 35, "woman", "a 35-year-old adult woman with dark brown hair in a neat chignon wearing a dusty rose tailored coat, ivory silk-matte shirt, charcoal slacks, and dark loafers", "soft even gallery light"),
    AdultSubjectSpec("adult_22", 27, "man", "a 27-year-old adult man with light brown hair wearing a muted ochre windbreaker jacket, white crewneck shirt, charcoal athletic trousers, and neutral sneakers", "crisp natural daylight from the left"),
    AdultSubjectSpec("adult_23", 32, "woman", "a 32-year-old adult woman with warm brown shoulder-length curls wearing a dark green ribbed turtleneck, plaid wool trousers, and brown leather lace-up shoes", "warm diffused indoor sunlight"),
    AdultSubjectSpec("adult_24", 36, "man", "a 36-year-old adult man with short black hair and thin-rimmed glasses wearing a dark olive shirt-jacket, slate knit polo, charcoal trousers, and dark leather sneakers", "clean overhead architectural daylight"),
    AdultSubjectSpec("adult_25", 29, "woman", "a 29-year-old adult woman with chestnut hair parted at the side wearing a navy double-breasted peacoat, cream knit sweater, dark tailored jeans, and black leather boots", "soft diffused natural light"),
)


def build_pass1_subject_prompt(
    subject: AdultSubjectSpec,
    pose_phrase: str,
    transparent_rgba: bool = True,
) -> str:
    """Build a strict, adult-only Qwen Image 2.1 Turbo prompt for Pass 1 human-form imprinting."""
    core = (
        f"Realistic editorial photograph of {subject.description}, "
        f"{pose_phrase}, natural adult human proportions, realistic clothing folds and footwear, "
        f"sharp focus, {subject.lighting}."
    )
    if transparent_rgba:
        prompt = (
            "This is an RGBA format image with transparency. "
            f"{core} "
            "Cleanly isolated full figure with crisp edges, no cast background scenery. "
            "The image has an alpha channel and a transparent background."
        )
    else:
        prompt = (
            f"{core} "
            "Photographed cleanly against a flat solid neutral light-gray seamless backdrop, "
            "with no background clutter or props."
        )
    return assert_safe_prompt(prompt, context="pass1_subject_prompt")


def build_pass2_bg_edit_prompt(
    subject: AdultSubjectSpec,
    pose_phrase: str,
    scene_description: str,
    camera_angle_desc: str,
) -> Tuple[str, str]:
    """Return `(edit_prompt, unified_scene_caption)` for Pass 2 feathered inverted-mask editing."""
    edit_prompt = (
        "Edit only the masked background area around the person in <image1>. "
        "Keep the foreground adult person from <image1> completely unchanged in pose, face, hair, "
        "clothing, scale, and exact position. "
        f"Replace the background with {scene_description}, strictly matching the 3D architectural "
        f"perspective and {camera_angle_desc}, with physically grounded floor contact, soft natural "
        f"contact shadows beneath the person, and consistent {subject.lighting}."
    )
    scene_caption = (
        f"Realistic photograph of {subject.description}, {pose_phrase}, "
        f"placed in {scene_description}, viewed from {camera_angle_desc}, "
        f"with {subject.lighting} and grounded contact shadows."
    )
    assert_safe_prompt(edit_prompt, context="pass2_edit_prompt")
    assert_safe_prompt(scene_caption, context="pass2_scene_caption")
    return edit_prompt, scene_caption


@dataclass(frozen=True)
class ObjectPlacementSpec:
    case_id: str
    base_archetype: str
    base_surface_prompt: str
    object_name: str
    object_shape: str
    object_prompt: str
    surface_location: str
    cx_norm: float
    cy_norm: float
    rx_norm: float
    ry_norm: float
    pitch_deg: float
    yaw_deg: float


# 8 standalone object-on-surface masked placement experiments (no mannequin needed!)
OBJECT_PLACEMENT_SPECS: Tuple[ObjectPlacementSpec, ...] = (
    ObjectPlacementSpec(
        case_id="obj_01_apple_on_table",
        base_archetype="table_and_wall",
        base_surface_prompt="a clean empty warm oak wooden dining table in front of a matte off-white plaster room wall, soft natural daylight from a side window, crisp perspective, no objects on the table",
        object_name="red_apple",
        object_shape="apple",
        object_prompt="a fresh glossy red apple with a short woody stem and small green leaf",
        surface_location="oak tabletop",
        cx_norm=0.52, cy_norm=0.61, rx_norm=0.09, ry_norm=0.09,
        pitch_deg=-12.0, yaw_deg=6.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_02_ceramic_mug_on_table",
        base_archetype="table_and_wall",
        base_surface_prompt="a clean empty walnut timber studio table in front of a light warm-gray concrete wall, diffused side daylight, crisp architectural perspective, empty tabletop",
        object_name="ceramic_mug",
        object_shape="mug",
        object_prompt="a handmade speckled stoneware ceramic coffee mug in matte cobalt blue",
        surface_location="walnut tabletop",
        cx_norm=0.45, cy_norm=0.60, rx_norm=0.10, ry_norm=0.11,
        pitch_deg=-10.0, yaw_deg=-8.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_03_potted_plant_on_plinth",
        base_archetype="minimal_plinth_blocks",
        base_surface_prompt="a minimalist architectural gallery interior with a clean rectangular pale gray limestone plinth block in the foreground and crisp white plaster walls, soft skylight, empty plinth top",
        object_name="potted_monstera",
        object_shape="pot_plant",
        object_prompt="a dark charcoal ceramic planter pot holding a lush green monstera houseplant with glossy fenestrated leaves",
        surface_location="top of the pale gray limestone plinth",
        cx_norm=0.50, cy_norm=0.54, rx_norm=0.14, ry_norm=0.18,
        pitch_deg=-6.0, yaw_deg=10.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_04_books_on_table",
        base_archetype="table_and_wall",
        base_surface_prompt="an empty pale birch drafting table against a clean minimalist beige architectural wall, even natural daylight, crisp 3D depth",
        object_name="hardcover_books",
        object_shape="box_stack",
        object_prompt="a neat stack of three cloth-bound hardcover architecture books in navy, cream, and terracotta",
        surface_location="pale birch tabletop",
        cx_norm=0.55, cy_norm=0.62, rx_norm=0.15, ry_norm=0.10,
        pitch_deg=-14.0, yaw_deg=-5.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_05_brass_lamp_on_table",
        base_archetype="table_and_wall",
        base_surface_prompt="an empty dark brushed-oak side table positioned in front of a pale sage plaster corner wall, calm afternoon window light",
        object_name="brass_table_lamp",
        object_shape="lamp",
        object_prompt="a mid-century brushed brass table lamp with a warm dome shade casting a gentle glow",
        surface_location="dark oak side table",
        cx_norm=0.48, cy_norm=0.52, rx_norm=0.13, ry_norm=0.19,
        pitch_deg=-8.0, yaw_deg=12.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_06_glass_vase_on_sill",
        base_archetype="window_bay_frame",
        base_surface_prompt="a deep recessed limestone architectural window bay with a clean wide flat stone windowsill and softly lit overcast exterior sky beyond, empty sill",
        object_name="glass_vase",
        object_shape="vase",
        object_prompt="a clear fluted glass vase holding fresh white tulips and eucalyptus stems",
        surface_location="wide limestone windowsill",
        cx_norm=0.50, cy_norm=0.56, rx_norm=0.11, ry_norm=0.17,
        pitch_deg=-4.0, yaw_deg=4.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_07_vintage_camera_on_table",
        base_archetype="table_and_wall",
        base_surface_prompt="a clean smooth matte-slate tabletop in front of a warm sandstone architectural backdrop wall, soft overhead studio light, completely empty table",
        object_name="vintage_camera",
        object_shape="rounded_rect",
        object_prompt="a classic silver-and-black mechanical 35mm film rangefinder camera resting cleanly on its base",
        surface_location="matte slate tabletop",
        cx_norm=0.50, cy_norm=0.61, rx_norm=0.12, ry_norm=0.09,
        pitch_deg=-11.0, yaw_deg=-6.0,
    ),
    ObjectPlacementSpec(
        case_id="obj_08_leather_bag_on_steps",
        base_archetype="staircase_steps",
        base_surface_prompt="clean architectural pale concrete indoor staircase steps with crisp sunlit risers and smooth plaster side wall, completely clear steps",
        object_name="leather_satchel",
        object_shape="rounded_rect",
        object_prompt="a structured cognac-brown leather messenger satchel with brass buckles sitting upright on the step",
        surface_location="second concrete stair step",
        cx_norm=0.50, cy_norm=0.60, rx_norm=0.14, ry_norm=0.12,
        pitch_deg=-8.0, yaw_deg=5.0,
    ),
)


def build_object_placement_prompt(spec: ObjectPlacementSpec) -> Tuple[str, str]:
    """Return `(edit_prompt, composite_caption)` for standalone masked object placement."""
    edit_prompt = (
        f"Keep the entire unmasked {spec.surface_location} and surrounding architectural room from <image1> "
        "completely unchanged in geometry, texture, lighting, and camera angle. "
        f"Inside only the masked region on the {spec.surface_location}, place {spec.object_prompt}, "
        "resting solidly on the surface with physically accurate scale, 3D perspective, reflections, "
        "and a soft grounded contact shadow."
    )
    caption = (
        f"Realistic still-life photograph of {spec.object_prompt} resting on the {spec.surface_location} "
        f"within {spec.base_surface_prompt}, with crisp architectural geometry and soft natural contact shadows."
    )
    assert_safe_prompt(edit_prompt, context="object_placement_edit_prompt")
    assert_safe_prompt(caption, context="object_placement_caption")
    return edit_prompt, caption


def build_seam_harmonize_prompt(fg_desc: str, bg_desc: str) -> str:
    """Return a strict Qwen Image 2.1 prompt for piecemeal multi-layer seam & shadow harmonization."""
    prompt = (
        f"Keep the exact pose, identity, clothing, scale, and placement of {fg_desc} and all architectural "
        f"structures of {bg_desc} from <image1> completely unchanged. "
        "Refine only the masked contact boundaries and shadow zones so rim lighting, ambient occlusion, "
        "and grounded contact shadows blend naturally into one coherent photograph."
    )
    return assert_safe_prompt(prompt, context="seam_harmonize_prompt")
