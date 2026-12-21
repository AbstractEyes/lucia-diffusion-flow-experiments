#!/usr/bin/env python3
"""Deterministic, High-Entropy, Commercial-Clean Wave C Prompt Factory (14,000 Native 1024px Prompts).

Generates strictly unique, Age-23+/SFW, IP-free, anti-turnaround, zero-signage prompts across
all 5 native Core v2 `BUCKETS_1024` aspect ratios (`1024x1024`, `1152x896`, `896x1152`,
`1280x768`, `768x1280`):

  - `z_anime_distill8_v2` (5,000): Booru-First + Plain-English-Second (cinematic anime lighting)
  - `z_anime_clear_v2`    (5,000): Booru-First + Plain-English-Second (bright TV cel-anime, disjoint RNG stream!)
  - `z_cartoon_saturday_v2` (4,000): `saturd4ym0rning` 2D Western cartoons (strictly zero signs/text/marquees!)

Every generated prompt is verified at generation time against `wave_b_specs.text_has_safety_block`,
anti-turnaround, and IP-blocker invariants.
"""
from __future__ import annotations

import hashlib
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_b_specs import text_has_safety_block

# Exact native Core v2 1024-stage buckets (every H,W divisible by 16 and patches divisible by 32 -> pad_len==0!)
BUCKETS_1024: Tuple[Tuple[str, int, int], ...] = (
    ("1024x1024", 1024, 1024),
    ("1152x896", 1152, 896),
    ("896x1152", 896, 1152),
    ("1280x768", 1280, 768),
    ("768x1280", 768, 1280),
)

PORTRAIT_BUCKETS = (("896x1152", 896, 1152), ("768x1280", 768, 1280), ("1024x1024", 1024, 1024))
LANDSCAPE_BUCKETS = (("1152x896", 1152, 896), ("1280x768", 1280, 768), ("1024x1024", 1024, 1024))
BALANCED_BUCKETS = BUCKETS_1024

# Strict cartoon anti-text / anti-signage guard (prevents LoRA trigger bleeding onto bus marquees/signs!)
CARTOON_FORBIDDEN_TEXT_RE = re.compile(
    r"\b(sign|signs|signage|marquee|billboard|banner|logo|text|lettering|newspaper|headline|poster|label|caption|speech bubble)\b",
    re.IGNORECASE,
)

# Hard anti-IP / anti-turnaround guard
WAVE_C_FORBIDDEN_RE = re.compile(
    r"\b(ghibli|miyazaki|disney|pixar|simpsons|pokemon|naruto|bleach|one piece|dragon ball|marvel|dc comics|"
    r"character sheet|turnaround|multiple views|reference sheet|grey background|white background|simple background|"
    r"school uniform|serafuku|sailor collar|watermark|signature)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WaveCPromptItem:
    index: int
    sample_id: str
    pool: str
    category: str
    bucket_name: str
    width: int
    height: int
    seed: int
    prompt: str


# =============================================================================
# ANIME VOCABULARY POOLS (Strictly Age-23+, Original, Rich Visual Diversity)
# =============================================================================

_ANIME_STYLES: Tuple[Tuple[str, str], ...] = (
    ("anime style, cel shading", "crisp theatrical anime illustration"),
    ("anime style, cel shading, clean lineart", "clean modern TV anime illustration"),
    ("anime style, painterly shading, vibrant colors", "richly shaded cinematic anime illustration"),
    ("anime style, soft lighting, pastel palette", "sunlit slice-of-life anime illustration"),
    ("anime style, warm tones, detailed background", "warm atmospheric anime illustration"),
    ("anime style, crisp ink outlines, dynamic lighting", "vivid adventure anime illustration"),
    ("anime style, watercolor wash background, cel shading", "hand-painted anime scenic illustration"),
    ("anime style, golden hour lighting, rich color", "golden-hour cinematic anime illustration"),
)

_ANIME_ADULT_WOMEN: Tuple[Tuple[str, str], ...] = (
    ("1woman, adult, short silver hair, brown eyes", "an adult woman in her late twenties with short silver hair and warm brown eyes"),
    ("1woman, adult, wavy chestnut hair, green eyes, round glasses", "an adult woman in her thirties with wavy chestnut hair, emerald eyes, and round brass spectacles"),
    ("1woman, adult, long braided auburn hair, amber eyes, freckles", "an adult woman with a long auburn braid, amber eyes, and light freckles"),
    ("1woman, adult, dark bob haircut, steady dark eyes", "a composed adult woman in her thirties with a sleek dark bob and steady eyes"),
    ("1woman, adult, high ponytail, warm hazel eyes", "an energetic adult woman with dark brown hair tied in a high ponytail and hazel eyes"),
    ("1woman, adult, silver-streaked hair bun, kind eyes, mature", "a poised older woman in her fifties with silver-streaked hair pinned in a neat bun"),
    ("1woman, adult, curly dark hair, bright brown eyes", "a cheerful adult woman with curly dark hair and warm brown eyes"),
    ("1woman, adult, shoulder-length blonde hair, blue eyes", "an adult woman in her late twenties with shoulder-length honey-blonde hair and blue eyes"),
    ("1woman, adult, braided black hair, warm smile, mature", "a friendly adult woman in her forties with braided black hair and a warm smile"),
    ("1woman, adult, tousled copper hair, olive eyes", "a focused adult woman with tousled copper hair and sharp olive eyes"),
    ("1woman, adult, ash-grey wavy hair, calm expression", "a thoughtful adult woman with ash-grey wavy hair and a calm expression"),
    ("1woman, adult, dark blue-black hair, tied half-up, glasses", "a meticulous adult woman with dark blue-black hair tied half-up and thin-framed glasses"),
)

_ANIME_ADULT_MEN: Tuple[Tuple[str, str], ...] = (
    ("1man, adult, messy black hair, grey eyes, rugged", "a rugged adult man in his late twenties with windswept black hair and steady grey eyes"),
    ("1man, adult, bearded, salt-and-pepper hair, warm smile, mature", "a friendly bearded man in his fifties with salt-and-pepper hair and laugh lines"),
    ("1man, adult, short brown hair, rectangular glasses, focused", "a scholarly adult man in his thirties with short brown hair and rectangular spectacles"),
    ("1man, adult, wavy dark hair, warm brown eyes, stubbled", "a relaxed adult man in his thirties with wavy dark hair and light stubble"),
    ("1man, adult, silver hair, mustache, distinguished, older", "a distinguished older man in his sixties with neatly combed silver hair and a trim mustache"),
    ("1man, adult, tied-back dark hair, sharp amber eyes", "a weathered adult man with dark hair tied in a low knot and keen amber eyes"),
    ("1man, adult, curly auburn hair, cheerful expression", "an upbeat adult man in his late twenties with curly auburn hair and a bright grin"),
    ("1man, adult, cropped black hair, broad shoulders, calm", "a sturdy adult man in his forties with closely cropped black hair and a calm gaze"),
    ("1man, adult, sandy-blonde hair, green eyes, windswept", "a traveler in his thirties with tousled sandy-blonde hair and green eyes"),
    ("1man, adult, dark hair, round spectacles, gentle smile", "a gentle adult man in his forties with dark hair and round tortoiseshell glasses"),
)

_ANIME_OUTFITS: Tuple[Tuple[str, str], ...] = (
    ("cream knit sweater, burgundy scarf, dark trousers", "a cozy cream knit sweater, burgundy scarf, and dark wool trousers"),
    ("tan canvas field jacket, messenger satchel, leather boots", "a cropped tan canvas field jacket, leather satchel, and sturdy boots"),
    ("navy traveling coat, woven scarf, gloves", "a long dark navy traveling coat with a woven scarf"),
    ("sage linen shirt, brown leather workshop apron, rolled sleeves", "a sage-green linen shirt with rolled sleeves under a brown leather workshop apron"),
    ("olive utility jacket, striped shirt, denim trousers", "an olive utility jacket over a striped cotton shirt and denim trousers"),
    ("charcoal wool overcoat, cream turtleneck, plaid scarf", "a charcoal wool overcoat layered over a cream turtleneck and plaid scarf"),
    ("indigo artisan coat, canvas work pants, apron", "a traditional indigo-dyed artisan coat over rugged canvas work trousers"),
    ("ochre rain slicker, knit beanie, waterproof boots", "an ochre rain jacket, knit wool cap, and waterproof hiking boots"),
    ("rust corduroy jacket, flannel shirt, suspenders", "a rust corduroy jacket over a warm plaid flannel shirt"),
    ("white baker shirt, striped waist apron, neckerchief", "a crisp white baker shirt with a blue-and-white striped apron"),
    ("forest-green parka, woolen mittens, backpack", "a forest-green alpine parka and weathered canvas hiking pack"),
    ("tailored tweed vest, rolled dress shirt, pocket watch", "a tailored brown tweed vest over a crisp shirt with rolled cuffs"),
    ("teal windbreaker, cycling gloves, crossbody pack", "a vintage teal windbreaker and practical courier pack"),
    ("terracotta cardigan, long pleated skirt, ankle boots", "a warm terracotta cardigan, long charcoal skirt, and leather ankle boots"),
    ("dark quilted vest, chambray shirt, work boots", "a quilted slate vest over a blue chambray shirt and sturdy work boots"),
    ("plum kimono-style haori, linen tunic, wide trousers", "a deep plum woven haori jacket layered over a comfortable linen tunic"),
)

_ANIME_SOLO_ACTIVITIES: Tuple[Tuple[str, str], ...] = (
    ("holding ceramic teacup, sitting, wooden train interior", "sitting beside a wooden passenger train window, cradling a steaming ceramic teacup with both hands"),
    ("pouring pour-over coffee, cafe counter, brass kettle", "carefully pouring hot water from a gooseneck copper kettle into a ceramic coffee dripper on a sunlit cafe counter"),
    ("sketching in notebook, wooden bench, fountain pen", "sketching architectural studies in an open linen sketchbook with a fountain pen on a park bench"),
    ("tuning acoustic guitar, sunlit music room", "seated on a wooden stool tuning an acoustic guitar beside stacks of sheet music"),
    ("pruning bonsai tree, workshop table, small shears", "trimming a miniature maple bonsai tree on a sunlit timber workbench using brass shears"),
    ("shaping pottery clay, spinning potter wheel, ceramic studio", "shaping a tall stoneware vase on a spinning pottery wheel inside a breezy ceramic studio"),
    ("arranging fresh wildflowers, florist table, glass vases", "arranging bright sunflowers, eucalyptus, and lavender into glass vases at a corner flower shop"),
    ("repairing mechanical pocket watch, jeweler loupe, workbench", "adjusting tiny brass gears inside an open pocket watch under a warm banker lamp"),
    ("kneading bread dough, flour-dusted wooden table, bakery", "kneading rustic sourdough loaves on a flour-dusted oak counter beside a warm brick oven"),
    ("inspecting botanical specimens, greenhouse, magnifying glass", "examining blooming orchids and fern fronds inside a glasshouse filled with terracotta pots"),
    ("playing wooden violin, arched stone courtyard", "playing a warm varnished violin beside ivy-draped stone arches"),
    ("reading thick hardcover book, tall bookshelves, reading lamp", "reading a leather-bound atlas tucked inside a quiet secondhand bookshop alcove"),
    ("painting canvas on easel, sunny balcony, palette", "painting a coastal landscape with gouache on a wooden easel overlooking tiled rooftops"),
    ("grinding tea leaves, stone mill, tatami room", "grinding fresh green tea leaves beside iron kettles in a serene timber teahouse"),
    ("folding origami cranes, sunlit veranda, paper sheets", "folding crisp colored paper cranes on a low cedar table overlooking a garden pond"),
    ("checking brass telescope, wooden observatory deck", "adjusting a polished brass refractor telescope on a hilltop wooden observatory balcony"),
    ("carving wooden cello scroll, wood shavings, luthier bench", "carving a spruce violin scroll with fine chisels amidst curled wood shavings"),
    ("stirring simmering soup pot, rustic kitchen, wooden spoon", "tasting simmering vegetable stew from a cast-iron pot in a sunlit cottage kitchen"),
    ("sorting glass spice jars, wooden shelves, apothecary", "organizing amber glass herb jars and dried chamomile bundles on tall wooden shelves"),
    ("gripping drawn steel katana, rain, cobblestone alley", "standing alert in a rain-slicked cobblestone alley, gripping the wrapped hilt of a steel katana cleanly with both hands"),
    ("holding paper lantern, misty shrine stone steps", "walking steadily up mossy stone shrine steps while carrying a warm glowing paper lantern"),
    ("steering wooden ferry helm, harbor breeze, maritime wheel", "gripping the wooden wheel of a classic harbor ferryboat looking out across sparkling waves"),
    ("sifting roasted coffee beans, roastery tray", "inspecting freshly roasted coffee beans cooling in a wide copper mesh tray"),
    ("embroidering floral tapestry, wooden hoop, sunny window", "stitching an intricate botanical tapestry stretched in a wooden embroidery hoop by an open window"),
)

_ANIME_SETTINGS: Tuple[Tuple[str, str], ...] = (
    ("snowy pine mountains, winter sunlight", "with snow-covered pine mountains sparkling outside in crisp morning winter light"),
    ("cobblestone European plaza, warm afternoon sun", "set along a lively sun-dappled cobblestone plaza framed by flower boxes"),
    ("rain-slicked lantern alley, dusk reflections", "in a rain-slicked lantern-lit alley at blue dusk with warm golden puddle reflections"),
    ("terraced seaside town, golden sunset, ocean bay", "overlooking a terraced coastal town and shimmering ocean bay at golden sunset"),
    ("autumn maple river bridge, fallen red leaves", "along a stone river bridge scattered with crimson and gold autumn maple leaves"),
    ("sunlit timber greenhouse, lush botanical plants", "inside a sunlit glass-and-iron conservatory overflowing with lush green foliage"),
    ("cozy neighborhood bakery, warm glowing interior", "inside a warm timber-beamed bakery filled with golden loaves and copper pans"),
    ("hillside train platform, towering summer clouds", "beside a quiet rural railway platform beneath towering white summer cumulus clouds"),
    ("quiet wooden library, afternoon sunbeams", "inside a tall cedar-paneled library illuminated by dusty golden afternoon sunbeams"),
    ("misty cedar mountain trail, morning fog", "along a misty cedar forest trail where pale morning sunbeams pierce the fog"),
    ("canal-side stone walkway, willow trees, spring breeze", "beside a tranquil stone canal lined with weeping willows and drifting spring petals"),
    ("harbor wooden pier, sailboats, clear blue sky", "on a weathered wooden harbor pier with bobbing sailboats under a crisp azure sky"),
    ("hilltop windmill meadow, wildflowers, breezy sky", "on a breezy green hillside dotted with wildflowers and a rotating stone windmill"),
    ("twilight rooftop garden, string lights, city skyline", "on a lush rooftop vegetable garden strung with warm incandescent bulbs at twilight"),
    ("alpine chalet veranda, crisp mountain lake", "on a carved timber chalet balcony overlooking an emerald alpine lake"),
    ("antique clockmaker workshop, warm desk lamps", "inside a richly cluttered clockmaker workshop glowing with warm amber brass lamps"),
)

_ANIME_FRAMING_SOLO: Tuple[Tuple[str, str, Tuple[Tuple[str, int, int], ...]], ...] = (
    ("upper body, three-quarter view", "medium close-up three-quarter view", BALANCED_BUCKETS),
    ("upper body, side profile", "expressive side-profile upper-body view", BALANCED_BUCKETS),
    ("cowboy shot, dynamic angle", "three-quarter cowboy shot", PORTRAIT_BUCKETS),
    ("medium shot, eye level", "balanced eye-level medium shot", BALANCED_BUCKETS),
    ("medium wide shot, environmental portrait", "environmental medium-wide shot showing the rich setting around them", LANDSCAPE_BUCKETS),
)

_ANIME_TWO_PERSON_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    ("seated across outdoor cafe table, espresso cups, croissants", "seated clearly separated across a round wooden outdoor cafe table over espresso cups and warm croissants"),
    ("playing wooden chess game, park stone table, autumn trees", "sitting across from each other at a stone park table absorbed in a friendly chess match under autumn trees"),
    ("examining rolled architectural blueprints, timber workbench", "standing on opposite sides of a sunlit drafting table pointing at rolled architectural blueprints"),
    ("sharing steaming ramen bowls, wooden counter, warm lanterns", "seated side by side with clear spacing along a warm timber ramen counter chatting cheerfully"),
    ("tending raised greenhouse flowerbeds, watering cans", "working calmly on opposite sides of a sunlit greenhouse table repotting rosemary and terracotta planters"),
    ("walking together along canal bridge, carrying tote bags", "strolling side by side with distinct space between them across a stone canal bridge carrying market totes"),
    ("playing guitar and violin duet, sunlit veranda", "performing a lively acoustic guitar and violin duet seated on wooden chairs on a breezy veranda"),
    ("sorting antique books, wooden ladder, cozy bookshop", "organizing tall stacks of hardcover books on opposite sides of a cozy timber bookshop aisle"),
    ("painting wooden sailboat hull, harbor drydock", "working together with clear separation beside a vintage wooden skiff on a sunny harbor slipway"),
    ("drinking iced tea on porch steps, summer wind chimes", "relaxing on sunlit wooden porch steps with cold glasses of barley tea while glass wind chimes sway"),
    ("packing fresh market produce into woven crates, farmers stall", "arranging crisp apples, carrots, and herbs into wooden crates at a bright outdoor produce stall"),
    ("brewing herbal tea around hearth kettle, mountain cabin", "chatting warmly across a low cedar table over steaming ceramic teacups in a timber mountain lodge"),
)

_ANIME_HANDS_PROPS: Tuple[Tuple[str, str], ...] = (
    ("close-up on hands, holding ceramic teacup, rising steam", "cradling a handmade glazed ceramic teacup carefully with both hands as gentle steam curls upward"),
    ("focus on hands, writing with brass fountain pen, open journal", "holding a brass fountain pen cleanly between fingers while writing neat notes in a sunlit leather journal"),
    ("focus on hands, pouring matcha whisk, bamboo chasen", "whisking frothy green matcha tea inside a stoneware bowl with a carved bamboo whisk"),
    ("focus on hands, kneading braided pastry dough, flour", "braiding golden brioche dough cleanly with both flour-dusted hands on a maple baking board"),
    ("focus on hands, assembling miniature wooden ship model, tweezers", "guiding a tiny wooden rigging spar into a miniature sailing ship model using fine brass tweezers"),
    ("focus on hands, playing grand piano keys, sheet music", "playing a warm upright piano with both hands poised naturally across the ivory keys"),
    ("focus on hands, tying red silk ribbon around wrapped parcel", "tying a crisp crimson ribbon cleanly around a kraft-paper gift box with both hands"),
    ("focus on hands, trimming fresh herb stems, garden shears", "snipping fresh rosemary and thyme sprigs cleanly with forged steel garden shears over a woven basket"),
    ("focus on hands, holding vintage rangefinder camera, strap", "holding a classic silver-and-black mechanical rangefinder camera steadily with both hands"),
    ("focus on hands, painting miniature porcelain cup, fine brush", "painting delicate cobalt flowers onto a porcelain cup using a fine sable brush"),
    ("focus on hands, slicing ripe figs and bread, wooden board", "slicing rustic country bread and ripe figs cleanly with a chef knife on a walnut cutting board"),
    ("focus on hands, cradling fluffy calico kitten, cozy knit", "gently cradling a sleepy calico cat in both arms against a soft knitted sweater"),
)

_ANIME_FULLBODY_POSES: Tuple[Tuple[str, str, Tuple[Tuple[str, int, int], ...]], ...] = (
    ("full body, from above, high angle, standing beside vintage bicycle, both boots planted", "high-angle view looking down from above at them standing beside a vintage teal bicycle with both leather boots planted firmly on the flagstones", PORTRAIT_BUCKETS),
    ("full body, low angle, striding confidently up stone stairs, backpack", "dramatic low-angle full-body shot striding briskly up wide weathered stone hill stairs with a canvas pack", PORTRAIT_BUCKETS),
    ("full body, side view, riding classic commuter bicycle along river embankment", "crisp side-profile full-body shot pedaling a classic steel commuter bicycle smoothly along a sunlit river embankment", LANDSCAPE_BUCKETS),
    ("full body, three-quarter view, stepping across creek stepping stones, hiking boots", "dynamic full-body three-quarter shot stepping nimbly across smooth granite stepping stones over a clear mountain creek", BALANCED_BUCKETS),
    ("full body, from behind, looking out over coastal harbor railing", "scenic full-body view from three-quarters behind leaning lightly on a timber harbor railing overlooking the sunlit bay", PORTRAIT_BUCKETS),
    ("full body, wide shot, walking golden retriever along autumn boulevard", "wide full-body shot strolling along a golden leaf-strewn boulevard holding the leash of a cheerful golden retriever", LANDSCAPE_BUCKETS),
    ("full body, dynamic pose, carrying woven laundry basket across sunlit courtyard", "lively full-body shot carrying a wicker basket of sunlit linens across a cobblestone courtyard", PORTRAIT_BUCKETS),
    ("full body, high angle, umbrella in rain, wet stone crosswalk", "high-angle full-body shot walking cleanly under a clear vinyl umbrella across rain-slicked cobblestones glowing with warm shop light", PORTRAIT_BUCKETS),
    ("full body, three-quarter view, pausing on alpine ridge trail with wooden walking staff", "expansive full-body view standing firmly in hiking boots on a wildflower alpine ridge trail holding a carved wooden walking staff", PORTRAIT_BUCKETS),
    ("full body, eye level, pushing wooden flower cart down sunny market lane", "bright full-body shot wheeling a wooden cart overflowing with potted marigolds and daisies down a quiet lane", LANDSCAPE_BUCKETS),
)

_ANIME_SCENERY_NO_HUMANS: Tuple[Tuple[str, str], ...] = (
    ("vintage green tram, arched iron viaduct, terraced coastal town", "a classic cream-and-green hillside tram crossing an arched iron railway viaduct above a terraced coastal town and shimmering sea"),
    ("quiet wooden railway station, cedar benches, cherry blossoms", "a tranquil rural timber railway station framed by blooming pale pink spring trees and distant green ridges"),
    ("sunlit cobblestone canal, stone arch bridge, moored wooden skiffs", "a crystal-clear cobblestone canal spanned by an ivy-draped stone arch bridge with brightly painted wooden skiffs moored below"),
    ("misty hillside cedar shrine, vermilion torii gates, stone lanterns", "moss-covered stone lanterns and weathered vermilion wooden arches winding up a misty hillside cedar forest"),
    ("alpine steam locomotive, stone mountain bridge, pine valley", "a classic black-and-brass steam locomotive trailing white vapor across a curved stone viaduct above an emerald pine valley"),
    ("cozy glass botanical conservatory, arched iron roof, potted ferns", "a sunlit Victorian glass-and-iron botanical conservatory crowded with lush ferns, citrus trees, and terracotta pots"),
    ("old harbor lighthouse, rocky headland, dramatic cumulus clouds", "a whitewashed stone lighthouse perched on a grassy coastal headland overlooking crashing turquoise waves beneath towering apricot clouds"),
    ("rain-slicked traditional shopping lane, glowing warm paper lanterns, wet stones", "an atmospheric rain-slicked cobblestone lane after sunset lined with wooden eaves, warm glowing paper lanterns, and shimmering puddles"),
    ("sunlit wooden bakery interior, brick oven, shelves of golden bread", "the warm empty interior of an artisan timber bakery with golden crusty loaves cooling on oak racks beside a glowing brick oven"),
    ("floating summer clouds over hillside windmills, golden wheat field", "two weathered stone windmills turning gently above rolling golden fields and a winding dirt lane beneath towering summer clouds"),
    ("snowy alpine village rooftops, glowing cabin windows, twilight blue sky", "snow-blanketed timber chalet rooftops glowing with warm amber windows under a crisp indigo twilight sky"),
    ("serene Japanese-style wooden veranda, koi pond, red autumn maples", "a quiet polished cedar veranda opening onto a clear garden koi pond framed by fiery red autumn maple branches"),
    ("sunlit second-hand bookshop interior, wooden ladders, stacked volumes", "a lofty sun-drenched wooden bookshop packed floor to ceiling with colorful clothbound books, rolling ladders, and potted ivy"),
    ("fishing harbor at dawn, wooden trawlers, calm pastel reflections", "a peaceful coastal fishing harbor at rosy dawn with colorful wooden boats mirrored cleanly in glassy pastel water"),
    ("stone bridge over rushing turquoise gorge, lush summer forest", "an ancient mossy stone arch bridge spanning a rushing turquoise mountain gorge surrounded by sunlit summer foliage"),
    ("rooftop greenhouse atelier, drafting tables, glass jars, afternoon light", "a sunlit rooftop artist studio with timber drafting tables, glass paint jars, canvases, and panoramic views over red tiled roofs"),
)

_ANIME_CREATURES_COMPANIONS: Tuple[Tuple[str, str], ...] = (
    ("fluffy orange mountain fox, bushy white-tipped tail", "a fluffy orange mountain fox with alert ears and a white-tipped bushy tail"),
    ("plump calico cat, bright green eyes, red collar bell", "a plump calico cat with bright green eyes and a small brass collar bell"),
    ("cheerful shiba inu dog, curled tail, woven bandana", "a cheerful red shiba inu dog wearing a neat woven blue neckerchief"),
    ("snowy barn owl, speckled cream feathers, golden eyes", "a calm speckled barn owl with soft cream plumage and luminous golden eyes"),
    ("playful red panda, striped bushy tail, russet fur", "a curious red panda with russet fur and a ringed bushy tail"),
    ("sleek black cat, amber eyes, perched neatly", "a sleek black cat with bright amber eyes sitting tidily with paws tucked"),
    ("friendly corgi dog, upright ears, cheerful grin", "a friendly short-legged corgi with upright ears and a bright happy expression"),
    ("graceful white crane, slate wingtips, shallow stream", "a graceful white crane standing calmly beside shimmering reeds"),
    ("striped tabby cat, curled beside sunlit teacup", "a cozy orange-and-cream tabby cat perched beside steaming ceramic cups"),
    ("tiny green tree frog, perched on dewy lotus leaf", "a bright emerald tree frog resting cleanly on a dewy green leaf"),
    ("whimsical turquoise folklore river spirit dragon, small whiskers", "a small friendly turquoise folklore river dragon with golden whiskers coiled peacefully like a cat"),
    ("spotted mountain deer, velvety antlers, sunlit clearing", "a gentle dappled mountain stag standing alert among sunlit forest ferns"),
)


# =============================================================================
# WESTERN 2D CARTOON VOCABULARY POOLS (Saturday-Morning LoRA — Zero Signage!)
# =============================================================================

_CARTOON_STYLE_ENDINGS: Tuple[str, ...] = (
    "bold clean black ink outlines, vibrant flat cel colors, charming classic TV animation style, clean uncluttered surfaces",
    "crisp hand-drawn cartoon linework, expressive proportions, bright retro Saturday morning color palette, clean painted background",
    "thick clean ink contours, lively cartoon shading, cheerful mid-century animation color harmony, pure visual artwork",
    "vivid flat gouache background with crisp inked foreground characters, classic 2D animation cel aesthetic, clean solid colors",
)

_CARTOON_ANIMALS: Tuple[Tuple[str, str], ...] = (
    ("cheerful golden retriever", "wearing a navy skipper cap and yellow rain jacket"),
    ("friendly giant grizzly bear", "wearing a tall white chef toque and bright blue baker apron"),
    ("mischievous masked raccoon", "wearing a blue-and-white striped sailor shirt and tilted captain cap"),
    ("clever red fox", "wearing a tan belted trench coat and classic brown fedora"),
    ("wise plump barn owl", "wearing oversized round spectacles and a crisp green bow tie"),
    ("upbeat orange tabby cat", "wearing red denim overalls and a polka-dot neckerchief"),
    ("determined brown beaver", "wearing a yellow hard hat and leather carpenter tool belt"),
    ("enthusiastic river otter", "wearing a teal knit vest and striped wool scarf"),
    ("gentle bespectacled badger", "wearing a burgundy tweed waistcoat and brass pocket watch"),
    ("bouncy short-legged corgi", "wearing a bright green postal satchel and matching cap"),
    ("jolly emperor penguin", "wearing a cozy knitted red sweater and earmuffs"),
    ("resourceful spotted dalmatian", "wearing classic red suspenders and tall yellow boots"),
    ("cheerful green tree frog", "wearing a miniature woven straw sunhat and vest"),
    ("studious brown hedgehog", "wearing tiny round glasses and a mustard cardigan"),
    ("proud fluffy mallard duck", "wearing a striped boating blazer and red bow tie"),
    ("relaxed round capybara", "wearing a floral camp shirt and canvas sun hat"),
    ("nimble gray squirrel", "wearing a stitched leather aviator cap and brass goggles"),
    ("kind mountain goat", "wearing a chunky Nordic knit sweater and hiking backpack"),
)

_CARTOON_ANIMAL_ACTIONS: Tuple[str, ...] = (
    "proudly balancing a gleaming metal tray of frosted cinnamon rolls inside a cozy brick bakery",
    "peering enthusiastically through an oversized brass spyglass from the bow of a bobbing red wooden tugboat",
    "sorting towering teetering stacks of colorful hardcover books at a warm wooden library desk with a glowing desk lamp",
    "inspecting glowing mystery footprints along a misty cobblestone lane with a giant magnifying glass",
    "stirring a bubbling copper soup kettle overflowing with bright vegetables in a bustling cottage kitchen",
    "hammering together a whimsical multi-story wooden birdhouse on a sunlit carpenter workbench",
    "steering a bright yellow vintage school bus with a completely blank plain yellow roof panel down a leafy avenue",
    "watering giant prize-winning pumpkins and sunflowers in a vibrant backyard garden patch",
    "playing a shiny brass saxophone on a cobblestone plaza beneath twinkling string lanterns",
    "reeling in a comical oversized rubber boot from a sunny wooden lake pier with a bent bamboo fishing pole",
    "baking towering layered berry pancakes on a sizzling cast-iron griddle inside a cheerful cabin",
    "delivering tied brown paper parcels from the front basket of a bright red vintage bicycle",
    "painting a joyful rainbow mural across a wooden garden fence with dripping colorful paint buckets",
    "roasting golden marshmallows over a crackling campfire beside a striped canvas tent under starry skies",
    "paddling a bright orange wooden canoe smoothly down a sparkling forest river lined with pine trees",
    "organizing colorful glass jars of wildflower honey on rustic timber market shelves",
)

_CARTOON_HUMANS: Tuple[Tuple[str, str], ...] = (
    ("upbeat older woman mechanic with silver hair in a red bandana", "teal canvas overalls and cuffed sleeves holding a shiny silver wrench"),
    ("cheerful bearded lighthouse keeper in his fifties", "a chunky cream fisherman sweater, yellow oilskin coat, and wool cap"),
    ("eccentric curly-haired inventor in her thirties", "brass forehead goggles, olive utility apron, and mismatched striped socks"),
    ("jolly round pastry chef with a twirled mustache", "a crisp white double-breasted jacket, red neckerchief, and tall pleated chef hat"),
    ("energetic botanical explorer with braided dark hair", "a khaki pith hat, pocketed field vest, and sturdy brown hiking boots"),
    ("warm-hearted train engineer with a silver mustache", "blue striped denim overalls, red bandana, and peaked railway cap"),
    ("creative retired painter with paint-splattered spectacles", "a soft purple smock, cozy striped shirt, and corduroy beret"),
    ("friendly park ranger with freckles and a wide grin", "a crisp forest-green uniform shirt, wide-brimmed ranger hat, and canvas pack"),
    ("lively jazz trumpeter with sleek sunglasses and a big smile", "a sharp mustard blazer, crisp teal collared shirt, and polished loafers"),
    ("nimble clockmaker woman with a messy bun", "a brown leather apron, rolled plaid sleeves, and magnifying loupe"),
)

_CARTOON_HUMAN_SCENES: Tuple[str, ...] = (
    "standing proudly beside a restored vintage turquoise pickup truck in a sunlit roadside garage",
    "polishing a massive glowing lighthouse Fresnel lens overlooking crashing turquoise ocean waves",
    "testing a comical clockwork wooden bird automaton on a cluttered attic workshop bench",
    "frosting a towering three-tier strawberry celebration cake in a sunny tiled patisserie",
    "sketching rare giant tropical orchids beside a sparkling jungle waterfall",
    "leaning cheerfully out the cab window of a colorful green-and-red vintage steam locomotive crossing a canyon bridge",
    "setting up a wooden easel along a breezy cliffside meadow dotted with red poppies",
    "guiding friendly squirrels and bluebirds along a sunlit pine forest boardwalk",
    "tooting a jubilant melody beside a bright park bandstand lined with colorful bunting",
    "winding a whimsical wall of cuckoo clocks and swinging brass pendulums in a cozy timber shop",
)

_CARTOON_ENSEMBLE_SCENES: Tuple[str, ...] = (
    "a cheerful golden retriever driver steering a bright yellow school bus with a plain unmarked yellow front hood, packed with smiling tabby cats, a corgi, and a parrot peering happily out the side windows along a sunny tree-lined avenue",
    "a raccoon captain and an excited otter first mate sailing a plump red-and-white wooden tugboat across bouncy turquoise ocean waves with friendly seagulls overhead",
    "a grizzly bear baker and a tiny hedgehog apprentice frosting giant glazed donuts together at a sunlit wooden bakery counter",
    "an older woman mechanic and her loyal spotted dalmatian tightening bolts on a quirky vintage turquoise camper van beside a mountain overlook",
    "a fox detective and a bespectacled barn owl inspecting mysterious giant pawprints across a mossy wooden bridge in an autumn park",
    "a trio of cheerful woodland critters — a beaver, a duck, and a frog — launching a colorful patchwork hot-air balloon from a sunny wildflower hill",
    "two friendly cartoon explorers in khaki hats paddling a long wooden tandem canoe down a winding emerald canyon river past splashing beavers",
    "a jazz-playing cat on upright bass, a penguin on drums, and a fox on saxophone performing happily on a sunlit brick courtyard stage",
    "a cheerful older couple and their fluffy corgi riding a bright red vintage tandem bicycle with a wicker picnic basket along a coastal boardwalk",
    "a badger engineer and a squirrel conductor piloting a colorful miniature steam train winding through snowy pine hills",
    "a capybara gardener and a cheerful goat hauling a wheelbarrow heaped with giant orange pumpkins down a sunny orchard path",
    "an upbeat lighthouse keeper and an enthusiastic river otter tossing shiny sardines to laughing pelicans on a weathered harbor pier",
    "a jolly pastry chef and a bouncing corgi chasing a runaway rolling giant wheel of Swiss cheese down a cobbled village hill",
    "a mountain goat hiker and a bespectacled owl unfolding a huge colorful trail map at a breezy alpine overlook",
    "a tabby cat painter and a frog assistant dipping wide brushes into bright paint tins beside a cheerful wooden boat shed",
    "a beaver carpenter and a squirrel aviator testing a comical pedal-powered wooden biplane on a grassy meadow runway",
)

_CARTOON_WORLDS_NO_CHARS: Tuple[str, ...] = (
    "a whimsical hillside treehouse village linked by rope bridges and glowing round lanterns nestled among giant autumn oaks",
    "a cheerful colorful coastal harbor town with stacked pastel cottages, bobbing fishing boats, and a red-and-white striped lighthouse",
    "a cozy sunlit neighborhood bakery storefront with clean curved striped awnings and window displays full of golden croissants and berry tarts",
    "a vibrant retro roadside garage with smooth unmarked pastel gas pumps, a gleaming turquoise vintage truck, and cactus-dotted desert hills behind",
    "a bustling botanical glass conservatory dome surrounded by rainbow tulip beds, stone fountains, and swirling summer clouds",
    "a dramatic sunny canyon wooden trestle railway bridge curving over a sparkling turquoise river beneath towering red rock mesas",
    "a cozy snow-covered pine cabin glowing warmly with golden windows, curly chimney smoke, and a wooden sled resting by the porch under a starry indigo sky",
    "a charming vintage wooden boathouse perched over a glassy lily-pad pond framed by weeping willows and bright summer dragonflies",
    "a sunny windmill farm perched on rolling emerald hills with spinning wooden sails, picket fences, and a bright red barn",
    "a lively cobbled town square fountain surrounded by colorful timber-framed cottages, hanging flower baskets, and striped market umbrellas",
    "a serene woodland campfire clearing with a vintage canvas tent, stacked firewood, a hanging enamel kettle, and glowing fireflies at dusk",
    "a cheerful seaside boardwalk with colorful striped beach cabanas, bobbing sailboats, and puffy cream cumulus clouds over teal waves",
    "a quirky hilltop clockmaker cottage with oversized spinning brass gears on the timber gable and terraced herb gardens below",
    "a bright alpine cable-car station painted red and yellow perched above pine cliffs and sparkling snowy peaks",
    "a peaceful riverside watermill turning slowly beside mossy stepping stones, wildflowers, and an arched stone footbridge",
    "a colorful rooftop greenhouse workshop stacked with terracotta pots, watering cans, and blooming sunflowers overlooking pastel city rooftops",
)

_CARTOON_TIME_MOODS: Tuple[str, ...] = (
    "under a crisp bright morning sky",
    "bathed in warm sunny afternoon light",
    "under a glowing apricot golden-hour sunset",
    "with playful fluffy cumulus clouds drifting overhead",
    "in cozy lantern-lit blue twilight",
    "during a cheerful breezy spring afternoon",
)


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def _pick_bucket(rng: random.Random, pool: Sequence[Tuple[str, int, int]]) -> Tuple[str, int, int]:
    return pool[rng.randrange(len(pool))]


def _make_anime_prompt(rng: random.Random, category: str) -> Tuple[str, Tuple[str, int, int]]:
    style_tags, style_desc = _ANIME_STYLES[rng.randrange(len(_ANIME_STYLES))]
    setting_tags, setting_desc = _ANIME_SETTINGS[rng.randrange(len(_ANIME_SETTINGS))]

    if category == "solo_craft":
        char_pool = _ANIME_ADULT_WOMEN if rng.random() < 0.55 else _ANIME_ADULT_MEN
        char_tags, char_desc = char_pool[rng.randrange(len(char_pool))]
        out_tags, out_desc = _ANIME_OUTFITS[rng.randrange(len(_ANIME_OUTFITS))]
        act_tags, act_desc = _ANIME_SOLO_ACTIVITIES[rng.randrange(len(_ANIME_SOLO_ACTIVITIES))]
        fr_tags, fr_desc, bpool = _ANIME_FRAMING_SOLO[rng.randrange(len(_ANIME_FRAMING_SOLO))]
        bucket = _pick_bucket(rng, bpool)
        booru = f"{style_tags}, solo, {char_tags}, {fr_tags}, {out_tags}, {act_tags}, {setting_tags}, detailed background"
        eng = f"A {style_desc} in {fr_desc}: {char_desc}, wearing {out_desc}, {act_desc}, {setting_desc}."
        return f"{booru}. {eng}", bucket

    if category == "two_adults":
        # Distinct genders or clearly distinct silhouettes so zero fusion!
        combo = rng.randrange(3)
        if combo == 0:
            c1 = _ANIME_ADULT_MEN[rng.randrange(len(_ANIME_ADULT_MEN))]
            c2 = _ANIME_ADULT_WOMEN[rng.randrange(len(_ANIME_ADULT_WOMEN))]
            who_tag = "2people, adults, 1man, 1woman"
        elif combo == 1:
            i1, i2 = rng.sample(range(len(_ANIME_ADULT_WOMEN)), 2)
            c1, c2 = _ANIME_ADULT_WOMEN[i1], _ANIME_ADULT_WOMEN[i2]
            who_tag = "2people, adults, 2women"
        else:
            i1, i2 = rng.sample(range(len(_ANIME_ADULT_MEN)), 2)
            c1, c2 = _ANIME_ADULT_MEN[i1], _ANIME_ADULT_MEN[i2]
            who_tag = "2people, adults, 2men"
        o1, o2 = rng.sample(_ANIME_OUTFITS, 2)
        sc_tags, sc_desc = _ANIME_TWO_PERSON_SCENARIOS[rng.randrange(len(_ANIME_TWO_PERSON_SCENARIOS))]
        bucket = _pick_bucket(rng, LANDSCAPE_BUCKETS)
        booru = (
            f"{style_tags}, {who_tag}, medium wide shot, distinct figures, {sc_tags}, "
            f"{o1[0]}, {o2[0]}, {setting_tags}, detailed background"
        )
        eng = (
            f"A {style_desc} showing two clearly separated adults {sc_desc}: on the left {c1[1]} in {o1[1]}, "
            f"and on the right {c2[1]} in {o2[1]}, {setting_desc}."
        )
        return f"{booru}. {eng}", bucket

    if category == "hands_props":
        char_pool = _ANIME_ADULT_WOMEN if rng.random() < 0.55 else _ANIME_ADULT_MEN
        char_tags, char_desc = char_pool[rng.randrange(len(char_pool))]
        out_tags, out_desc = _ANIME_OUTFITS[rng.randrange(len(_ANIME_OUTFITS))]
        hp_tags, hp_desc = _ANIME_HANDS_PROPS[rng.randrange(len(_ANIME_HANDS_PROPS))]
        bucket = _pick_bucket(rng, BALANCED_BUCKETS)
        booru = f"{style_tags}, solo, {char_tags}, medium close-up, {hp_tags}, {out_tags}, {setting_tags}, detailed background"
        eng = f"A {style_desc} focusing cleanly on the hands and craftsmanship: {char_desc}, wearing {out_desc}, {hp_desc}, {setting_desc}."
        return f"{booru}. {eng}", bucket

    if category == "full_body":
        char_pool = _ANIME_ADULT_WOMEN if rng.random() < 0.55 else _ANIME_ADULT_MEN
        char_tags, char_desc = char_pool[rng.randrange(len(char_pool))]
        out_tags, out_desc = _ANIME_OUTFITS[rng.randrange(len(_ANIME_OUTFITS))]
        pose_tags, pose_desc, bpool = _ANIME_FULLBODY_POSES[rng.randrange(len(_ANIME_FULLBODY_POSES))]
        bucket = _pick_bucket(rng, bpool)
        booru = f"{style_tags}, solo, {char_tags}, {pose_tags}, {out_tags}, {setting_tags}, detailed background"
        eng = f"A {style_desc} capturing a {pose_desc}: {char_desc} wearing {out_desc}, {setting_desc}."
        return f"{booru}. {eng}", bucket

    if category == "scenery":
        sc_tags, sc_desc = _ANIME_SCENERY_NO_HUMANS[rng.randrange(len(_ANIME_SCENERY_NO_HUMANS))]
        bucket = _pick_bucket(rng, LANDSCAPE_BUCKETS)
        booru = f"{style_tags}, no humans, wide shot, scenery, {sc_tags}, {setting_tags}, detailed background"
        eng = f"A wide {style_desc} with no people: {sc_desc}, {setting_desc}."
        return f"{booru}. {eng}", bucket

    # category == "creatures_companions"
    cr_tags, cr_desc = _ANIME_CREATURES_COMPANIONS[rng.randrange(len(_ANIME_CREATURES_COMPANIONS))]
    if rng.random() < 0.55:
        char_pool = _ANIME_ADULT_WOMEN if rng.random() < 0.55 else _ANIME_ADULT_MEN
        char_tags, char_desc = char_pool[rng.randrange(len(char_pool))]
        out_tags, out_desc = _ANIME_OUTFITS[rng.randrange(len(_ANIME_OUTFITS))]
        bucket = _pick_bucket(rng, BALANCED_BUCKETS)
        booru = f"{style_tags}, solo, {char_tags}, animal companion, {cr_tags}, {out_tags}, {setting_tags}, detailed background"
        eng = (
            f"A {style_desc} of {char_desc} in {out_desc} gently petting and caring for {cr_desc} perched nearby, "
            f"{setting_desc}."
        )
        return f"{booru}. {eng}", bucket
    else:
        bucket = _pick_bucket(rng, BALANCED_BUCKETS)
        booru = f"{style_tags}, no humans, animal focus, {cr_tags}, {setting_tags}, detailed background"
        eng = f"A lively {style_desc} featuring {cr_desc} resting naturally in the foreground, {setting_desc}."
        return f"{booru}. {eng}", bucket


def _make_cartoon_prompt(rng: random.Random, category: str) -> Tuple[str, Tuple[str, int, int]]:
    ending = _CARTOON_STYLE_ENDINGS[rng.randrange(len(_CARTOON_STYLE_ENDINGS))]
    setting_desc = _ANIME_SETTINGS[rng.randrange(len(_ANIME_SETTINGS))][1].replace("sign", "arch")
    mood = _CARTOON_TIME_MOODS[rng.randrange(len(_CARTOON_TIME_MOODS))]

    if category == "animal_trade":
        ani_who, ani_wear = _CARTOON_ANIMALS[rng.randrange(len(_CARTOON_ANIMALS))]
        act = _CARTOON_ANIMAL_ACTIONS[rng.randrange(len(_CARTOON_ANIMAL_ACTIONS))]
        bucket = _pick_bucket(rng, BALANCED_BUCKETS)
        prompt = (
            f"saturd4ym0rning Classic 2D Saturday morning cartoon illustration of {_article(ani_who)} {ani_who} {ani_wear}, "
            f"{act}, {setting_desc}, {mood}, {ending}."
        )
        return prompt, bucket

    if category == "adult_human":
        who, wear = _CARTOON_HUMANS[rng.randrange(len(_CARTOON_HUMANS))]
        sc = _CARTOON_HUMAN_SCENES[rng.randrange(len(_CARTOON_HUMAN_SCENES))]
        bucket = _pick_bucket(rng, PORTRAIT_BUCKETS if rng.random() < 0.5 else BALANCED_BUCKETS)
        prompt = (
            f"saturd4ym0rning Classic 2D Saturday morning cartoon illustration of {_article(who)} {who} wearing {wear}, "
            f"{sc}, {setting_desc}, {mood}, {ending}."
        )
        return prompt, bucket

    if category == "ensemble_vehicle":
        ens = _CARTOON_ENSEMBLE_SCENES[rng.randrange(len(_CARTOON_ENSEMBLE_SCENES))]
        bucket = _pick_bucket(rng, LANDSCAPE_BUCKETS)
        prompt = (
            f"saturd4ym0rning Classic 2D Saturday morning cartoon illustration of {ens}, "
            f"{setting_desc}, {mood}, {ending}."
        )
        return prompt, bucket

    if category == "action_comedy":
        a1, w1 = _CARTOON_ANIMALS[rng.randrange(len(_CARTOON_ANIMALS))]
        a2, w2 = _CARTOON_ANIMALS[rng.randrange(len(_CARTOON_ANIMALS))]
        gags = (
            "cheerfully juggling three colorful striped fruit pies across a sunny town picnic lawn",
            "flying an oversized diamond kite with long ribbon tails on a breezy green hilltop",
            "ice-skating merrily in matching wool scarves across a frozen forest pond",
            "tugging playfully on a giant stubborn carrot sprouting in a sunny vegetable patch",
            "balancing tall stacks of colorful picnic hampers while crossing a mossy footbridge",
            "splashing joyfully while washing a vintage turquoise truck with fluffy soap suds",
            "racing miniature wooden sailboats down a sparkling cobblestone park stream",
            "setting up a giant brass stargazing telescope beside a cozy hilltop cabin at dusk",
        )
        gag = gags[rng.randrange(len(gags))]
        bucket = _pick_bucket(rng, LANDSCAPE_BUCKETS if rng.random() < 0.6 else BALANCED_BUCKETS)
        prompt = (
            f"saturd4ym0rning Classic 2D Saturday morning cartoon illustration of {_article(a1)} {a1} {w1} and "
            f"{_article(a2)} {a2} {w2} {gag}, {setting_desc}, {mood}, {ending}."
        )
        return prompt, bucket

    # category == "cartoon_world"
    world = _CARTOON_WORLDS_NO_CHARS[rng.randrange(len(_CARTOON_WORLDS_NO_CHARS))]
    bucket = _pick_bucket(rng, LANDSCAPE_BUCKETS)
    prompt = (
        f"saturd4ym0rning Classic 2D Saturday morning cartoon background illustration with no characters: "
        f"{world}, {setting_desc}, {mood}, {ending}."
    )
    return prompt, bucket


def _validate_prompt(pool: str, prompt: str) -> None:
    if text_has_safety_block(prompt):
        raise ValueError(f"Safety block triggered in Wave C prompt ({pool}): {prompt[:160]}")
    if WAVE_C_FORBIDDEN_RE.search(prompt):
        raise ValueError(f"Forbidden IP/turnaround token in Wave C prompt ({pool}): {prompt[:160]}")
    if pool == "z_cartoon_saturday_v2":
        if not prompt.startswith("saturd4ym0rning "):
            raise ValueError(f"Missing cartoon trigger in {pool}: {prompt[:80]}")
        if CARTOON_FORBIDDEN_TEXT_RE.search(prompt):
            raise ValueError(f"Forbidden signage/text term in cartoon prompt: {prompt[:160]}")
    else:
        if not prompt.startswith("anime style, "):
            raise ValueError(f"Anime prompt must start with canonical booru tags: {prompt[:80]}")


# Exact category weights matching Core v2 capability priorities
ANIME_CATEGORY_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("solo_craft", 0.26),
    ("two_adults", 0.18),
    ("hands_props", 0.14),
    ("full_body", 0.14),
    ("scenery", 0.14),
    ("creatures_companions", 0.14),
)

CARTOON_CATEGORY_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("animal_trade", 0.32),
    ("adult_human", 0.24),
    ("ensemble_vehicle", 0.20),
    ("action_comedy", 0.12),
    ("cartoon_world", 0.12),
)

POOL_BASE_SEEDS: Dict[str, int] = {
    "z_anime_distill8_v2": 20261201,
    "z_anime_clear_v2": 20262301,
    "z_cartoon_saturday_v2": 20263401,
}


def _stratified_category_for_index(
    idx: int,
    base_seed: int,
    weights: Tuple[Tuple[str, float], ...],
) -> str:
    """Prefix-stable stratified category schedule: every 100-item block hits exact target proportions."""
    block_idx, offset = divmod(idx, 100)
    block: List[str] = []
    for c, w in weights:
        block.extend([c] * int(round(100 * w)))
    while len(block) < 100:
        block.append(weights[len(block) % len(weights)][0])
    block = block[:100]
    random.Random(base_seed + 7919 * (block_idx + 1)).shuffle(block)
    return block[offset]


def build_wave_c_prompt_plan(pool: str, count: int) -> List[WaveCPromptItem]:
    """Deterministically build `count` strictly unique, prefix-stable, safety-verified Wave C prompts."""
    if pool not in POOL_BASE_SEEDS:
        raise ValueError(f"Unknown Wave C pool: {pool!r} (expected one of {sorted(POOL_BASE_SEEDS)})")
    base_seed = POOL_BASE_SEEDS[pool]

    is_cartoon = pool == "z_cartoon_saturday_v2"
    weights = CARTOON_CATEGORY_WEIGHTS if is_cartoon else ANIME_CATEGORY_WEIGHTS

    seen_hashes: Set[str] = set()
    items: List[WaveCPromptItem] = []

    for idx in range(count):
        cat = _stratified_category_for_index(idx, base_seed, weights)
        item_rng = random.Random(base_seed + idx * 1009 + 37)
        prompt = ""
        bucket = BUCKETS_1024[0]
        for attempt in range(40):
            prompt, bucket = _make_cartoon_prompt(item_rng, cat) if is_cartoon else _make_anime_prompt(item_rng, cat)
            h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=12).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                break
        else:
            # Rare fallback (only for ultra-short scenery pools): append deterministic time-of-day detail
            extra_light = (
                "crisp morning air", "soft dappled afternoon sun", "cool blue twilight",
                "warm amber evening glow", "fresh after-rain sparkle", "breezy sunlit atmosphere",
                "clear high-altitude light", "gentle overcast daylight",
            )
            prompt = f"{prompt[:-1]}, {extra_light[idx % len(extra_light)]}, {extra_light[(idx // 8) % len(extra_light)]}."
            seen_hashes.add(hashlib.blake2b(prompt.encode("utf-8"), digest_size=12).hexdigest())

        _validate_prompt(pool, prompt)
        seed = base_seed + idx * 97 + 13
        sample_id = f"{pool}_{idx:06d}"
        items.append(
            WaveCPromptItem(
                index=idx,
                sample_id=sample_id,
                pool=pool,
                category=cat,
                bucket_name=bucket[0],
                width=bucket[1],
                height=bucket[2],
                seed=seed,
                prompt=prompt,
            )
        )
    return items
