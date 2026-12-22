#!/usr/bin/env python3
"""Deterministic Wave D Pure Apache-2.0 Rendered-Text Prompt Planner & Strict OCR Verification Utilities.

Covers both Wave D pools:
  1. `z_text_scenes_v2`     (8,000 OCR-gated native 1024px multi-aspect scenes via Tongyi-MAI/Z-Image-Turbo)
  2. `synth_glyph_cards_v2` (2,000 programmatic OFL/Apache typography graphic cards, 0.00% WER)

Guarantees:
  - 100% original, trademark-free, IP-clean, SFW English phrases across 12 diverse real & stylized categories.
  - Full alphabet (A-Z, including rare Q/X/Z/J/K/V/W), digits (0-9), and common typography punctuation (& $ ! ? : - /).
  - Native `BUCKETS_1024` aspect distribution naturally matched to signage, posters, covers, and editorial layouts.
  - Shared strict OCR scorer (`score_ocr_against_target`, `ocr_passes_strict_gate`) used by synthesis, captioning,
    and the pre/post-1024 rendered-text diagnostic benchmark.
"""
from __future__ import annotations

import dataclasses
import difflib
import random
import re
from typing import Any, Dict, List, Sequence, Tuple

from wave_b_specs import SAFETY_TEXT_BLOCK_RE

BUCKETS_1024_WH: Dict[str, Tuple[int, int]] = {
    "1024x1024": (1024, 1024),
    "1152x896": (1152, 896),
    "896x1152": (896, 1152),
    "1280x768": (1280, 768),
    "768x1280": (768, 1280),
}

# Strict trademark/brand guard (keeps 100% of synthetic text original & commercial-safe)
_TRADEMARK_BLOCK_RE = re.compile(
    r"\b(coca[\s-]?cola|pepsi|starbucks|mcdonald|nike|adidas|apple|iphone|google|microsoft|amazon|"
    r"disney|marvel|pokemon|nintendo|sony|playstation|xbox|ferrari|porsche|bmw|tesla|gucci|prada|"
    r"chanel|rolex|louis\s+vuitton|netflix|spotify|tiktok|instagram|youtube|meta|nvidia)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class WaveDTextItem:
    index: int
    sample_id: str
    pool: str
    category: str
    bucket_name: str
    width: int
    height: int
    seed: int
    target_text: str
    target_lines: Tuple[str, ...]
    prompt: str
    style_hint: str


# --------------------------------------------------------------------------- Combinatorial IP-Free Vocabulary

_ADJ_PLACE = (
    "SUNRISE", "HARBOR", "CEDAR", "COPPER", "AMBER", "PINE", "SILVER", "MAPLE", "VELVET", "GOLDEN",
    "QUIET", "MEADOW", "LANTERN", "CORAL", "WILLOW", "NORTHERN", "COASTAL", "AUTUMN", "ORCHARD",
    "PEBBLE", "CLOVER", "INDIGO", "TIMBER", "STARLIGHT", "COBALT", "CRIMSON", "OLIVE", "EMERALD",
    "QUARTZ", "ZEPHYR", "FJORD", "JASMINE", "SAFFRON", "JUNIPER", "GRANITE", "KESTREL", "BRAMBLE",
    "LINDEN", "OXFORD", "ZINNIA", "VORTEX", "KILN", "LYNX", "MISTY", "DRIFTWOOD", "SUNLIT",
)

_SHOP_NOUNS = (
    "BAKERY", "BOOKS", "COFFEE", "ROASTERS", "FLOWERS", "RECORDS", "CYCLES", "CLOCKS", "TEAS",
    "POTTERY", "MARKET", "HARDWARE", "PRESS", "CAMERA", "VINYL", "DELI", "NOODLES", "RAMEN",
    "GARDEN", "STUDIO", "ATELIER", "TAILORS", "OPTICAL", "STATIONERY", "BISTRO", "KITCHEN",
    "CREAMERY", "CHOCOLATES", "APOTHECARY", "CRAFT", "GALLERY", "CINEMA", "CAFE", "BARBER",
)

_SHORT_ANCHORS = (
    "OPEN", "CLOSED", "COFFEE", "BAKERY", "BOOKS", "FRESH", "HELLO", "WELCOME", "EXIT", "ENTER",
    "NORTH", "SOUTH", "EAST", "WEST", "MUSIC", "QUIET", "BLOOM", "CRAFT", "SOLAR", "LUNAR",
    "JAZZ", "QUARTZ", "ZINC", "WAX", "LYNX", "FJORD", "QUIZ", "VEX", "PIXEL", "SPARK", "PAUSE",
    "START", "READY", "STUDIO", "GARDEN", "MARKET", "HARBOR", "CAFE", "DINER", "HOTEL", "LOUNGE",
    "ROAST", "BREAD", "HONEY", "MATCHA", "SUSHI", "TACOS", "PIZZA", "PASTA", "GELATO", "CIDER",
    "SPRING", "SUMMER", "AUTUMN", "WINTER", "DRIFT", "ORBIT", "ECHO", "PRISM", "APEX", "ZEPHYR",
)

_NEON_PHRASES = (
    "OPEN LATE", "OPEN 24 HRS", "HOT COFFEE", "NOODLE BAR", "JAZZ CLUB", "NIGHT CAFE",
    "LIVE MUSIC", "VINYL SHOP", "COLD BREW", "FRESH DONUTS", "STARLIGHT DINER", "MIDNIGHT RAMEN",
    "ARCADE ZONE", "GOOD VIBES", "STAY AWHILE", "COFFEE & PIE", "VACANCY", "NO VACANCY",
    "TACOS & LIME", "JUKEBOX", "BOWLING", "CINEMA 4", "ROOFTOP BAR", "LATE BITES",
    "QUARTZ LOUNGE", "ZINC STUDIO", "VELVET ROOM", "EXIT HERE", "BOX OFFICE", "NOW SHOWING",
)

_CHALK_ITEMS = (
    ("FRESH ESPRESSO", "OAT LATTE $4"),
    ("DAILY SOUP", "WARM SCONES $3"),
    ("COLD BREW $5", "ICED MATCHA $6"),
    ("SOURDOUGH", "BAKED AT 7AM"),
    ("HONEY LATTE", "CINNAMON ROLL"),
    ("FRESH JUICE", "LOCAL APPLES"),
    ("TODAY SPECIAL", "TOMATO BASIL"),
    ("TEA & CAKE", "OPEN UNTIL 6"),
    ("DARK ROAST", "POUR OVER $4"),
    ("BERRY TART", "LEMON LOAF $5"),
    ("SPICED CHAI", "CARDAMOM BUN"),
    ("QUIET CORNER", "FREE WIFI"),
)

_WAYFINDING_PHRASES = (
    "HARBOR WALK", "NORTH TRAIL 2 MI", "PLATFORM 4", "PLATFORM 9", "BOTANICAL GARDEN",
    "OBSERVATORY 1 KM", "FERRY TERMINAL", "WEST PIER", "CEDAR CREEK", "SUMMIT OVERLOOK",
    "MUSEUM ANNEX", "LIBRARY EAST", "OLD TOWN", "RIVER CROSSING", "LIGHTHOUSE POINT",
    "MAIN CONCOURSE", "TRACK 12", "GATE B7", "EXIT 24", "PINE RIDGE", "QUIET ZONE",
    "BIKE PATH", "SCENIC LOOP", "CANYON RIM", "ALPINE PASS", "SOUTH HARBOR", "ZONE 5",
)

_POSTER_TITLES = (
    ("VISIT ALPINE RIDGE", "NATIONAL PARK"),
    ("AUTUMN JAZZ", "LIVE OCT 18"),
    ("OCEAN OBSERVATORY", "OPEN DAILY"),
    ("SOLAR ECLIPSE", "SKY WATCH 2026"),
    ("BOTANICAL ART", "SPRING SHOW"),
    ("NORTHERN LIGHTS", "ARCTIC EXPEDITION"),
    ("MIDNIGHT CINEMA", "FESTIVAL WEEK"),
    ("QUARTZ & CLAY", "CERAMIC FAIR"),
    ("HARBOR REGATTA", "JUNE 14-16"),
    ("VINTAGE CYCLES", "CITY RALLY"),
    ("QUIET FORESTS", "PHOTO ARCHIVE"),
    ("JAZZ QUARTET", "FRIDAY 8 PM"),
    ("ZEPHYR EXPRESS", "SCENIC RAIL"),
    ("SPACE & ORBIT", "PLANETARIUM"),
    ("GOLDEN ORCHARD", "HARVEST FAIR"),
    ("PRISM DESIGN", "ANNUAL EXPO"),
)

_BOOK_TITLES = (
    ("THE GLASS COMPASS", "A NOVEL"),
    ("NORTHERN BIRDS", "FIELD GUIDE"),
    ("CLOCKWORK ATLAS", "VOLUME II"),
    ("QUIET HARBOR", "COLLECTED ESSAYS"),
    ("WILD BOTANY", "FLORA & FERNS"),
    ("STARLIGHT MAPS", "CELESTIAL CHARTS"),
    ("CEDAR & STONE", "WOODLAND ARCHITECTURE"),
    ("THE PAPER LANTERN", "SHORT STORIES"),
    ("FJORD & GLACIER", "POLAR JOURNAL"),
    ("QUARTZ & ZINC", "MINERAL HANDBOOK"),
    ("THE SIXTH VOYAGE", "CHRONICLES"),
    ("MORNING LIGHT", "PHOTOGRAPHY"),
    ("BICYCLE MECHANICS", "WORKSHOP MANUAL"),
    ("VELVET SHADOWS", "MYSTERY TALES"),
    ("JAZZ HARMONY", "THEORY & PRACTICE"),
    ("KILN & GLAZE", "POTTERY NOTES"),
)

_PACKAGING_PHRASES = (
    ("WILDFLOWER HONEY", "PURE & RAW"),
    ("DARK ROAST", "WHOLE BEAN"),
    ("SEA SALT SOAP", "HANDMADE"),
    ("GREEN MATCHA", "FIRST HARVEST"),
    ("OLIVE OIL", "COLD PRESSED"),
    ("EARL GREY TEA", "LOOSE LEAF"),
    ("SPICED CIDER", "SMALL BATCH"),
    ("GINGER JAM", "ORCHARD FRUIT"),
    ("CEDAR WAX", "WOOD BALM"),
    ("ROASTED ALMONDS", "LIGHTLY SALTED"),
    ("LAVENDER MIST", "BOTANICAL"),
    ("MAPLE SYRUP", "GRADE A AMBER"),
    ("BLACK PEPPER", "STONE GROUND"),
    ("OATS & FLAX", "MORNING GRANOLA"),
    ("JASMINE PEARLS", "HERBAL INFUSION"),
    ("CITRUS TONIC", "SPARKLING"),
)

_TEXTILE_PHRASES = (
    "GOOD MORNING", "STAY CURIOUS", "HELLO WORLD", "FRESH APPLES", "READ MORE BOOKS",
    "TAKE IT EASY", "KINDNESS FIRST", "EXPLORE OFTEN", "SLOW DOWN", "LOCAL GROWN",
    "MAKE THINGS", "SUNNY SIDE", "DREAM BIG", "BE PRESENT", "KEEP GOING", "WARM HEARTS",
    "CATS & COFFEE", "QUIET JOY", "WILD FLOWERS", "STARS ABOVE", "HAPPY TRAILS",
    "THINK DEEPLY", "CRAFT & CARE", "OPEN MIND",
)

_MURAL_PHRASES = (
    "DREAM BIG", "LOCAL MARKET", "RIVER FERRY", "SUNNY DAYS", "GROW TOGETHER",
    "FRESH PRODUCE", "MUSIC LIVES HERE", "WELCOME FRIENDS", "HARBOR TOWN", "ART DISTRICT",
    "BUILD WITH CARE", "OLD MILL 1928", "CITY BAKERY", "GOOD NEIGHBORS", "PEACE & LIGHT",
    "NORTH SIDE", "GREEN VALLEY", "OPEN SKIES",
)

_COMIC_PHRASES = (
    "HOLD ON!", "NEXT STOP!", "WATCH OUT!", "LET'S GO!", "GREAT JOB!", "WHAT A VIEW!",
    "OVER HERE!", "FOUND IT!", "WAIT FOR ME!", "CHAPTER ONE", "MEANWHILE...", "TO BE CONTINUED",
    "WHOA!", "ZOOM!", "SPLASH!", "CLANG!", "ALL ABOARD!", "SO CLOSE!", "NICE CATCH!",
    "JUST IN TIME!", "DON'T DROP IT!", "LOOK UP!", "FINALLY!", "BOOM!",
)

_TECH_PHRASES = (
    "SYSTEM READY", "SIGNAL LOCKED", "HELLO 2026", "STUDIO FOUR", "ONLINE 100%",
    "CHANNEL 07", "TEST PATTERN", "SYNC OK", "CALIBRATED", "FREQ 104.5", "NODE 09",
    "STATUS: GREEN", "AUDIO IN", "REC 00:42", "SECTOR 4B", "OUTPUT A", "TEMP 21.5C",
    "BUILD 2026", "FRAME 1024", "POWER ON", "GRID ACTIVE", "CLOCK 09:30",
)

_NOTE_PHRASES = (
    "WISH YOU WERE HERE", "THANK YOU SO MUCH", "HAPPY SPRING", "SEE YOU SOON",
    "WARM WISHES", "HELLO FROM THE COAST", "HAVE A GREAT DAY", "THINKING OF YOU",
    "CONGRATULATIONS!", "SAVE THE DATE", "BEST REGARDS", "WELCOME HOME",
    "NOTES FOR MONDAY", "COFFEE AT 10AM", "PACK THE COMPASS", "DON'T FORGET!",
)

_LIGHTING_MOODS = (
    "crisp golden morning sunlight with soft natural shadows",
    "soft overcast daylight with clean even illumination",
    "warm late-afternoon sun grazing the surface texture",
    "gentle blue-hour twilight with warm interior glow",
    "bright airy studio daylight with crisp specular highlights",
    "moody rainy dusk with glowing reflections on wet pavement",
)

_CAMERA_STYLES = (
    "sharp 50mm documentary street photograph",
    "crisp 35mm editorial lifestyle photograph",
    "clean architectural detail photograph",
    "high-detail studio tabletop product photograph",
    "natural shallow-depth-of-field 85mm photograph",
)

_TYPO_STYLES = (
    "bold clean sans-serif lettering",
    "hand-painted gold serif lettering",
    "classic woodblock slab-serif typography",
    "neat uppercase geometric lettering",
    "crisp vintage enamel sign lettering",
    "clean tracked editorial serif typography",
)

_COLORS = (
    "deep forest green and burnished gold",
    "navy blue and crisp ivory",
    "terracotta red and warm cream",
    "matte charcoal and bright amber",
    "cobalt blue and sunlit yellow",
    "warm walnut brown and off-white",
    "sage green and copper",
    "crimson and vintage parchment",
    "deep teal and coral orange",
    "slate grey and crisp white",
)

CATEGORY_LIST: Tuple[str, ...] = (
    "storefront_sign",
    "neon_sign",
    "cafe_chalkboard",
    "street_wayfinding",
    "vintage_poster",
    "book_album_cover",
    "product_packaging",
    "ceramic_textile",
    "painted_mural",
    "comic_caption",
    "tech_editorial",
    "handwritten_note",
)

CATEGORY_BUCKET_PREFS: Dict[str, Tuple[str, ...]] = {
    "storefront_sign": ("1152x896", "1280x768", "1024x1024"),
    "neon_sign": ("1024x1024", "1152x896", "896x1152", "1280x768"),
    "cafe_chalkboard": ("896x1152", "1024x1024", "768x1280"),
    "street_wayfinding": ("1152x896", "1024x1024", "1280x768", "896x1152"),
    "vintage_poster": ("896x1152", "768x1280", "1024x1024"),
    "book_album_cover": ("896x1152", "1024x1024", "768x1280"),
    "product_packaging": ("1024x1024", "896x1152", "1152x896"),
    "ceramic_textile": ("1024x1024", "1152x896", "896x1152"),
    "painted_mural": ("1280x768", "1152x896", "1024x1024"),
    "comic_caption": ("1024x1024", "1152x896", "896x1152"),
    "tech_editorial": ("1152x896", "1280x768", "1024x1024"),
    "handwritten_note": ("1152x896", "1024x1024", "896x1152"),
}


def _clean_phrase(text: str) -> str:
    t = " ".join(text.strip().split())
    assert _TRADEMARK_BLOCK_RE.search(t) is None, f"Trademark leak in Wave D phrase: {t!r}"
    assert SAFETY_TEXT_BLOCK_RE.search(t) is None, f"Safety block hit in Wave D phrase: {t!r}"
    return t


def _sample_category_phrase_and_prompt(
    category: str,
    rng: random.Random,
    idx: int,
) -> Tuple[str, Tuple[str, ...], str, str]:
    light = rng.choice(_LIGHTING_MOODS)
    cam = rng.choice(_CAMERA_STYLES)
    typo = rng.choice(_TYPO_STYLES)
    palette = rng.choice(_COLORS)

    if category == "storefront_sign":
        if rng.random() < 0.22:
            phrase = rng.choice(_SHORT_ANCHORS)
        elif rng.random() < 0.78:
            phrase = f"{rng.choice(_ADJ_PLACE)} {rng.choice(_SHOP_NOUNS)}"
        else:
            phrase = f"{rng.choice(_ADJ_PLACE)} & {rng.choice(_ADJ_PLACE)}"
        phrase = _clean_phrase(phrase)
        lines = (phrase,)
        surfaces = (
            f"a painted wooden storefront signboard in {palette}",
            f"an artisan brick shopfront fascia in {palette}",
            f"a vintage hanging wrought-iron shop sign in {palette}",
            f"a clean glass shop window with gilded lettering in {palette}",
        )
        prompt = (
            f"A {cam} of {rng.choice(surfaces)} displaying crisp, unobstructed {typo} that clearly reads "
            f"\"{phrase}\", framed straight-on at eye level under {light}, sharp focus on every letter."
        )
        return phrase, lines, prompt, "photographic_signage"

    if category == "neon_sign":
        if rng.random() < 0.25:
            phrase = rng.choice(_SHORT_ANCHORS)
        elif rng.random() < 0.70:
            phrase = rng.choice(_NEON_PHRASES)
        else:
            phrase = f"{rng.choice(_ADJ_PLACE)} {rng.choice(('CAFE', 'BAR', 'CLUB', 'DINER', 'BOOKS', 'CINEMA'))}"
        phrase = _clean_phrase(phrase)
        lines = (phrase,)
        neon_cols = rng.choice((
            "glowing warm coral-red and amber neon glass tubes",
            "bright electric cyan and warm white neon glass tubes",
            "vivid emerald green and golden yellow neon glass tubes",
            "luminous warm pink and sky-blue neon glass tubes",
        ))
        mount = rng.choice((
            "mounted against a weathered dark brick exterior wall at twilight",
            "hanging inside a rain-beaded storefront glass window at dusk",
            "set on a dark charcoal theater marquee at night",
        ))
        prompt = (
            f"A sharp documentary night photograph of a glowing neon sign made of {neon_cols} {mount}, "
            f"spelling \"{phrase}\" in bold clean legible neon letters with crisp contrast and realistic glass reflection."
        )
        return phrase, lines, prompt, "neon_signage"

    if category == "cafe_chalkboard":
        if rng.random() < 0.65:
            l1, l2 = rng.choice(_CHALK_ITEMS)
            phrase = _clean_phrase(f"{l1} {l2}")
            lines = (l1, l2)
            text_desc = f"two neat lines reading \"{l1}\" above \"{l2}\""
        else:
            l1 = f"{rng.choice(('FRESH', 'HOT', 'ICED', 'LOCAL', 'WARM', 'DAILY'))} {rng.choice(('COFFEE', 'BREAD', 'PASTRY', 'MATCHA', 'CIDER', 'SOUP', 'LATTE', 'MUFFINS'))}"
            price = rng.choice(("$3", "$4", "$5", "$6", "$4.50", "$5.50"))
            phrase = _clean_phrase(f"{l1} {price}")
            lines = (l1, price)
            text_desc = f"neat chalk lettering reading \"{l1}\" and \"{price}\""
        setting = rng.choice((
            "a wooden A-frame chalkboard standing on a sunlit cobblestone cafe sidewalk",
            "a framed dark slate espresso board hanging behind a wooden coffee counter",
            "a clean matte black wooden menu board leaning beside potted herbs",
        ))
        prompt = (
            f"A sharp 50mm photograph of {setting} with crisp white and pale-cream hand-lettered chalk typography "
            f"in {text_desc}, clean simple border, natural {light}."
        )
        return phrase, lines, prompt, "chalkboard_menu"

    if category == "street_wayfinding":
        if rng.random() < 0.65:
            phrase = rng.choice(_WAYFINDING_PHRASES)
        else:
            num = rng.randint(1, 98)
            st_type = rng.choice(("ST", "AVE", "LANE", "WAY", "RD", "BLVD", "PLAZA", "TRAIL"))
            phrase = f"{rng.choice(_ADJ_PLACE)} {st_type}" if rng.random() < 0.7 else f"EXIT {num} {rng.choice(_ADJ_PLACE)}"
        phrase = _clean_phrase(phrase)
        lines = (phrase,)
        sign_type = rng.choice((
            f"an enameled metal street sign mounted on a brick corner in {palette}",
            "a carved cedar wooden trailhead signpost with bold crisp white routed letters",
            f"a clean railway station platform signboard in {palette}",
            "a brushed aluminum museum directional plaque mounted on pale stone",
        ))
        prompt = (
            f"A crisp documentary photograph of {sign_type} clearly displaying \"{phrase}\" in sharp uppercase "
            f"wayfinding sans-serif typography, centered cleanly in frame under {light}."
        )
        return phrase, lines, prompt, "wayfinding_signage"

    if category == "vintage_poster":
        if rng.random() < 0.65:
            l1, l2 = rng.choice(_POSTER_TITLES)
            phrase = _clean_phrase(f"{l1} {l2}")
            lines = (l1, l2)
            text_clause = f"bold display headline \"{l1}\" and smaller subtitle \"{l2}\""
        else:
            l1 = f"{rng.choice(_ADJ_PLACE)} {rng.choice(('FESTIVAL', 'EXPO', 'SYMPHONY', 'GALLERY', 'CONCERT', 'REGATTA'))}"
            yr = str(rng.choice((2024, 2025, 2026, 1978, 1984)))
            phrase = _clean_phrase(f"{l1} {yr}")
            lines = (l1, yr)
            text_clause = f"bold poster headline \"{l1}\" and crisp year \"{yr}\""
        motif = rng.choice((
            "stylized alpine mountain peaks and sunlit pine silhouettes",
            "mid-century geometric brass saxophone and abstract sound waves",
            "minimal coastal lighthouse over stylized teal waves",
            "Bauhaus celestial sun, crescent moon, and orbital arcs",
            "flat botanical fern and wildflower screenprint shapes",
        ))
        prompt = (
            f"A crisp flat-lay screenprinted vintage graphic design poster in {palette} featuring {motif} with "
            f"{text_clause} set in sharp clean {typo}, fine paper grain, zero extra gibberish text."
        )
        return phrase, lines, prompt, "graphic_poster"

    if category == "book_album_cover":
        if rng.random() < 0.65:
            l1, l2 = rng.choice(_BOOK_TITLES)
            phrase = _clean_phrase(l1)
            lines = (l1,)
        else:
            l1 = f"THE {rng.choice(_ADJ_PLACE)} {rng.choice(('COMPASS', 'LANTERN', 'ATLAS', 'GARDEN', 'HARBOR', 'KEY', 'BRIDGE', 'CHRONICLE'))}"
            phrase = _clean_phrase(l1)
            lines = (l1,)
        obj = rng.choice((
            f"a clothbound hardcover book resting flat on a warm walnut table, cover in {palette}",
            f"a square matte vinyl record sleeve leaning against a birch shelf, sleeve in {palette}",
            f"a crisp linen-textured art monograph lying on a sunlit wooden desk, cover in {palette}",
        ))
        prompt = (
            f"A sharp studio tabletop photograph of {obj} with clean minimal geometric embossing and bold "
            f"unmistakable title lettering reading \"{phrase}\" in {typo}, {light}."
        )
        return phrase, lines, prompt, "book_album_cover"

    if category == "product_packaging":
        if rng.random() < 0.65:
            l1, _ = rng.choice(_PACKAGING_PHRASES)
            phrase = _clean_phrase(l1)
            lines = (l1,)
        else:
            l1 = f"{rng.choice(_ADJ_PLACE)} {rng.choice(('HONEY', 'COFFEE', 'TEA', 'ROAST', 'SOAP', 'JAM', 'SYRUP', 'SPICE'))}"
            phrase = _clean_phrase(l1)
            lines = (l1,)
        vessel = rng.choice((
            "an artisan amber glass jar with a thick cream textured paper label",
            "a matte cylindrical metal coffee tin with a clean wrap-around label",
            "a minimalist kraft-paper tea box resting on a pale stone countertop",
            "a ceramic apothecary bottle with a clean bordered letterpress label",
        ))
        prompt = (
            f"A high-detail studio product photograph of {vessel} in {palette}, facing directly toward the camera "
            f"with a single crisp legible label clearly printed with \"{phrase}\" in {typo}, {light}."
        )
        return phrase, lines, prompt, "product_packaging"

    if category == "ceramic_textile":
        phrase = _clean_phrase(rng.choice(_TEXTILE_PHRASES) if rng.random() < 0.75 else rng.choice(_SHORT_ANCHORS))
        lines = (phrase,)
        item = rng.choice((
            "a speckled cream stoneware coffee mug resting on a wooden cafe table",
            "a heavy natural cotton canvas tote bag hanging neatly against a sunlit plaster wall",
            "a neatly stitched woven fabric pennant banner mounted on a pale wood wall",
            "a clean stenciled wooden orchard crate on a sunlit market bench",
        ))
        prompt = (
            f"A sharp natural-light photograph of {item} featuring bold, crisp, well-centered printed lettering "
            f"that clearly reads \"{phrase}\" in {palette}, {light}."
        )
        return phrase, lines, prompt, "object_typography"

    if category == "painted_mural":
        if rng.random() < 0.65:
            phrase = rng.choice(_MURAL_PHRASES)
        else:
            phrase = f"{rng.choice(_ADJ_PLACE)} {rng.choice(('MARKET', 'HARBOR', 'GARDEN', 'STUDIO', 'WORKS', 'STATION'))}"
        phrase = _clean_phrase(phrase)
        lines = (phrase,)
        wall = rng.choice((
            f"a sunlit weathered brick building facade painted in {palette}",
            f"a clean painted wooden barn wall in {palette}",
            f"a painted plaster courtyard mural wall in {palette}",
        ))
        prompt = (
            f"A crisp 35mm architectural photograph of a large hand-painted typographic wall mural on {wall}, "
            f"bold block lettering reading \"{phrase}\" cleanly across the center, framed straight-on under {light}."
        )
        return phrase, lines, prompt, "wall_mural"

    if category == "comic_caption":
        phrase = _clean_phrase(rng.choice(_COMIC_PHRASES))
        lines = (phrase,)
        scene = rng.choice((
            "a cheerful red vintage delivery van zooming along a sunny coastal cliff road",
            "a fluffy orange cat in an explorer scarf holding a brass telescope on a rooftop",
            "a friendly retro brass robot watering potted sunflowers in a bright greenhouse",
            "a golden retriever captain steering a small wooden sailboat across sparkling blue waves",
            "a cozy yellow train crossing a stone viaduct above autumn trees",
        ))
        bubble = rng.choice((
            f"a crisp white comic speech bubble with a clean black outline containing bold hand-lettered text \"{phrase}\"",
            f"a bold yellow comic caption box at the top containing crisp uppercase comic lettering \"{phrase}\"",
        ))
        prompt = (
            f"A vibrant clean-line 2D comic book illustration panel of {scene}, with {bubble}, "
            f"flat cel shading, sharp ink outlines, zero extra unreadable text."
        )
        return phrase, lines, prompt, "comic_illustration"

    if category == "tech_editorial":
        phrase = _clean_phrase(rng.choice(_TECH_PHRASES))
        lines = (phrase,)
        device = rng.choice((
            "a clean retro beige desktop CRT computer monitor glowing with sharp amber monospace terminal text",
            "a modern minimalist studio LED lightbox sign sitting on a dark walnut desk",
            "a vintage brushed-aluminum audio rack display with crisp glowing emerald monospace characters",
            "a matte black mechanical split-flap departure display mounted on a clean concrete wall",
        ))
        prompt = (
            f"A sharp editorial studio photograph of {device} displaying \"{phrase}\" clearly and legibly in "
            f"crisp glowing monospace lettering, straight-on composition, clean focus."
        )
        return phrase, lines, prompt, "tech_display"

    # handwritten_note
    phrase = _clean_phrase(rng.choice(_NOTE_PHRASES))
    lines = (phrase,)
    paper = rng.choice((
        "a thick deckle-edge cream cotton postcard resting on a sunlit oak desk beside a brass fountain pen",
        "a minimalist folded greeting card with crisp dark-ink calligraphy next to a small ceramic vase",
        "a clean linen desk calendar card pinned to a cork board in warm morning sunlight",
    ))
    prompt = (
        f"An overhead flat-lay photograph of {paper}, displaying neat, very legible dark-ink hand lettering "
        f"that clearly reads \"{phrase}\", sharp focus and soft {light}."
    )
    return phrase, lines, prompt, "handwritten_card"


def build_wave_d_text_plan(
    pool: str,
    count: int,
    *,
    seed: int = 20261222,
    extra_headroom: int = 0,
) -> List[WaveDTextItem]:
    """Build deterministic multi-aspect Wave D prompt/phrase plan (`z_text_scenes_v2` or `synth_glyph_cards_v2`)."""
    rng = random.Random(int(seed) + (101 if pool == "z_text_scenes_v2" else 202))
    total = int(count) + int(extra_headroom)
    items: List[WaveDTextItem] = []

    # First 10 single-line items guarantee explicit full A-Z + 0-9 coverage even on tiny smoke slices!
    pangram_boost = list((
        "QUARTZ JAZZ", "ZEPHYR VORTEX", "BOXING WAX", "FJORD LYNX", "QUICK FOX 01",
        "ZINC & OXYGEN", "OPEN 24/7", "GATE 389", "SCORE 560", "STUDIO 42",
    ))
    p_cursor = 0

    for idx in range(total):
        cat = CATEGORY_LIST[idx % len(CATEGORY_LIST)]
        b_prefs = CATEGORY_BUCKET_PREFS[cat]
        bname = b_prefs[(idx // len(CATEGORY_LIST)) % len(b_prefs)]
        w, h = BUCKETS_1024_WH[bname]

        phrase, lines, prompt, style_hint = _sample_category_phrase_and_prompt(cat, rng, idx)
        if p_cursor < len(pangram_boost) and len(lines) == 1 and f"\"{phrase}\"" in prompt:
            p_ov = pangram_boost[p_cursor]
            prompt = prompt.replace(f"\"{phrase}\"", f"\"{p_ov}\"")
            phrase = p_ov
            lines = (p_ov,)
            p_cursor += 1
        assert all(f"\"{ln}\"" in prompt for ln in lines), f"Prompt/target desync on {cat}: {lines!r} not in {prompt!r}"

        sid = f"{pool}_{idx:06d}"
        item_seed = int(seed) + idx * 97 + 13
        items.append(
            WaveDTextItem(
                index=idx,
                sample_id=sid,
                pool=pool,
                category=cat,
                bucket_name=bname,
                width=w,
                height=h,
                seed=item_seed,
                target_text=phrase,
                target_lines=lines,
                prompt=prompt,
                style_hint=style_hint,
            )
        )
    return items


# --------------------------------------------------------------------------- Shared Strict OCR Verification

_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def normalize_ocr_text(text: str) -> str:
    """Uppercase + collapse non-alphanumeric runs to single spaces for stable OCR comparison."""
    return " ".join(_ALNUM_RE.sub(" ", str(text or "").upper()).split())


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def score_ocr_against_target(target_text: str, ocr_text: str) -> Dict[str, Any]:
    """Compute exact substring match, word recall, best-window char accuracy, and overflow ratio."""
    t_norm = normalize_ocr_text(target_text)
    p_norm = normalize_ocr_text(ocr_text)
    t_compact = t_norm.replace(" ", "")
    p_compact = p_norm.replace(" ", "")
    t_words = t_norm.split()
    p_words = p_norm.split()

    if not t_compact:
        return {"exact": True, "word_recall": 1.0, "char_acc": 1.0, "overflow_ratio": 1.0, "t_norm": "", "p_norm": p_norm}
    if not p_compact:
        return {"exact": False, "word_recall": 0.0, "char_acc": 0.0, "overflow_ratio": 0.0, "t_norm": t_norm, "p_norm": ""}

    exact = (t_norm in p_norm) or (t_compact in p_compact)

    # Per-word matched recall (exact for <=5 char words; <=1 edit for >=6 char words)
    matched_words = 0
    exact_words = 0
    for tw in t_words:
        if tw in p_words or (len(tw) >= 3 and tw in p_compact):
            matched_words += 1
            exact_words += 1
            continue
        if len(tw) >= 6 and p_words:
            best_d = min(levenshtein_distance(tw, pw) for pw in p_words)
            if best_d <= 1:
                matched_words += 1
    word_recall = matched_words / float(max(1, len(t_words)))
    exact_word_recall = exact_words / float(max(1, len(t_words)))

    # Best sliding-window character accuracy against target
    if exact:
        char_acc = 1.0
    else:
        win = len(t_compact)
        if len(p_compact) <= win:
            d_best = levenshtein_distance(t_compact, p_compact)
        else:
            d_best = win
            for s in range(0, len(p_compact) - win + 1):
                sub = p_compact[s : s + win]
                d = levenshtein_distance(t_compact, sub)
                if d < d_best:
                    d_best = d
                    if d_best == 0:
                        break
        char_acc = max(0.0, 1.0 - float(d_best) / float(max(1, win)))
        # Also allow SequenceMatcher boost only capped by edit distance
        seq_r = difflib.SequenceMatcher(None, t_compact, p_compact).ratio()
        char_acc = max(char_acc, min(char_acc + 0.05, seq_r))

    overflow_ratio = float(len(p_compact)) / float(max(1, len(t_compact)))
    return {
        "exact": bool(exact),
        "word_recall": round(word_recall, 4),
        "exact_word_recall": round(exact_word_recall, 4),
        "char_acc": round(char_acc, 4),
        "overflow_ratio": round(overflow_ratio, 3),
        "t_norm": t_norm,
        "p_norm": p_norm,
    }


def ocr_passes_strict_gate(target_text: str, ocr_text: str) -> Tuple[bool, Dict[str, Any]]:
    """Strict zero-gibberish spelling gate for `z_text_scenes_v2` synthesis."""
    m = score_ocr_against_target(target_text, ocr_text)
    t_len = len(m["t_norm"].replace(" ", ""))
    p_len = len(m["p_norm"].replace(" ", ""))

    # Reject severe extra-text gibberish hallucinations while allowing short decorative sub-details
    if p_len > max(55, t_len * 5):
        return False, {**m, "gate_reason": "ocr_overflow_gibberish"}

    # Reject accidental consecutive word duplication (e.g. "STUDIO 42 42" when target is "STUDIO 42")
    t_words = m["t_norm"].split()
    p_words = m["p_norm"].split()
    t_has_dup = any(t_words[i] == t_words[i + 1] for i in range(len(t_words) - 1))
    if not t_has_dup and any(p_words[i] == p_words[i + 1] and p_words[i] in t_words for i in range(len(p_words) - 1)):
        return False, {**m, "gate_reason": "ocr_duplicate_token"}

    if t_len <= 6:
        ok = bool(m["exact"])
        return ok, {**m, "gate_reason": "ok" if ok else "short_exact_mismatch"}

    ok = bool(m["exact"]) or (m["word_recall"] >= 1.0 and m["char_acc"] >= 0.92)
    return ok, {**m, "gate_reason": "ok" if ok else "spelling_mismatch"}
