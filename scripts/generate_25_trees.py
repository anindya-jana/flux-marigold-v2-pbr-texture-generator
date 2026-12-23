#!/usr/bin/env python3
"""Batch generator for 25 botanically diverse Blender Node Wrangler PBR trees using FLUX.2 [dev] 32B.

Per tree directory (<NN>_<species>/):
  - bark_01/                          2K native seamless RGB + NormalGL + Roughness + 16-bit Disp + preview/tile_2x2.png
  - bark_02/                          2K native seamless alternate bark (different seed & character)
  - leaf/{summer,spring,autumn,damaged}/          2K RGBA cutout + Translucency, pixel-locked geometry
  - leaf_cluster/{summer,spring,autumn,damaged}/  2K RGBA cutout + Translucency, pixel-locked geometry
  - fruit_flower/                     2K RGBA cutout + Translucency (omitted for weeping_willow & quaking_aspen)
  - twig_atlas/                       2K RGBA cutout + Translucency sheet of 5 separate non-overlapping twigs
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

COMFY_ROOT = os.path.realpath(os.environ.get("COMFYUI_DIR") or os.path.dirname(os.path.realpath(__file__)))
VENV_PYTHON = os.path.join(
    COMFY_ROOT,
    ".venv",
    "Scripts" if os.name == "nt" else "bin",
    "python.exe" if os.name == "nt" else "python",
)
MAIN_PY = os.path.join(COMFY_ROOT, "main.py")
WORKFLOWS_DIR = os.path.join(COMFY_ROOT, "workflows")
INPUT_DIR = os.path.join(COMFY_ROOT, "input")
OUTPUT_DIR = os.path.join(COMFY_ROOT, "output")
SERVER_LOG = os.path.join(tempfile.gettempdir(), "comfyui_25trees.log")

BASE_SEED = 10000

TWIG_ATLAS_SYSTEM_PROMPT = (
    "You are the prompt upsampler of a 3D botanical twig and branch atlas generator for Blender foliage cards. "
    "Expand the user's short tree twig request into ONE detailed, self-contained caption describing "
    "a clean orthographic studio atlas sheet on a pure solid white backdrop (#FFFFFF). "
    "Output only the caption, with no greetings, explanations, Markdown, headings, JSON, or quotes.\n\n"
    "Strict atlas layout rules:\n"
    "- Arrangement: arrange 5 clearly separated, non-overlapping bare woody twigs and small forked shoots neat "
    "side-by-side or in parallel rows cleanly inside the central 78% of the square frame, with generous unbroken "
    "pure matte white (#FFFFFF) spacing between every twig AND around all four borders. Zero crossing twigs; "
    "bare woody shoots with winter buds and leaf scars, zero foliage leaves unless bud scales are noted.\n"
    "- Background & Lighting: solid seamless flat pure white studio lightbox backdrop (#FFFFFF), "
    "100% uniform shadowless top-and-bottom diffused studio lighting, zero cast shadows, zero contact shadows, zero vignette.\n"
    "- Detail: strictly perpendicular 90-degree flat overhead orthographic flat-lay. Specify species-accurate bark "
    "on thin shoots, fine lenticels, terminal and lateral buds, leaf scars, bark fissures, tiny lichen flecks, "
    "and clean cut stem ends, tack-sharp edge-to-edge with zero bokeh. Typical length 80 to 150 words.\n\n"
    "Output only the caption.\n"
)

TREES = [
    {
        "num": 1, "slug": "white_oak", "name": "White Oak",
        "bark_01": "deeply fissured pale ash-gray white oak tree bark with coarse vertical ridges, scaly plates, and sparse pale crustose lichen",
        "bark_02": "aged buttress trunk white oak bark with wide flaky grayish-brown vertical blocks, mossy crevices, and deep weathered furrows",
        "leaf": "white oak tree leaf with 7 rounded finger-like deeply scalloped lobes, dull medium-green blade, pale yellow-green central midrib, lateral veins, and short stout petiole",
        "cluster": "botanical branchlet cluster of 6 lobed green white oak leaves radiating from a slender grayish-brown woody twig with crisp midribs and rounded lobe sinuses",
        "spring": "fresh bright chartreuse and tender lime-green young spring oak leaf color with silky translucent yellow-green margins",
        "autumn": "rich deep burgundy-russet, warm bronze, and burnt orange autumn oak leaf tones with golden-ochre veins",
        "damaged": "mostly healthy medium-green white oak leaf with a few small scattered brown spots, slight dry browning on two lobe tips, and one small neat edge nibble",
        "fruit_flower": "botanical pair of mature tan oblong white oak acorns seated in bumpy warty saucer-shaped gray-brown woody cupules attached to a short oak twig",
        "twig_atlas": "5 separate bare grayish-brown white oak woody twigs and small forked shoots with clustered rounded blunt reddish-brown terminal buds, angled leaf scars, and fine lenticels",
    },
    {
        "num": 2, "slug": "red_maple", "name": "Red Maple",
        "bark_01": "smooth light-gray young to middle-aged red maple bark breaking into thin flaky long vertical strips and shallow grooves",
        "bark_02": "mature red maple trunk bark with dark gray-brown shaggy scaly vertical plates peeling at the edges and subtle greenish moss patches",
        "leaf": "red maple tree leaf with 3 to 5 pointed triangular palmate lobes, coarsely toothed serrated margins, medium green upper blade, and reddish-crimson petiole stem",
        "cluster": "botanical cluster of 6 green red-maple palmate leaves with red petioles radiating from a reddish-brown slender woody stem",
        "spring": "young spring red maple foliage in bright lime-green edged with fresh rosy-crimson tips and bright red petioles",
        "autumn": "vibrant brilliant scarlet, fiery crimson-red, and vermilion-orange autumn red maple leaves with bright orange-yellow main veins",
        "damaged": "mostly healthy green red maple foliage with a few tiny scattered dark specks, slight dry wear on two marginal teeth, and one small clean pinhole",
        "fruit_flower": "botanical cluster of paired reddish-pink double-winged red maple samara seed helicopters hanging from delicate slender stalks",
        "twig_atlas": "5 separate bare shiny reddish-brown red maple twigs and opposite-branched shoots with plump blunt glossy red winter flower-bud clusters and pale lenticels",
    },
    {
        "num": 3, "slug": "silver_birch", "name": "Silver Birch",
        "bark_01": "chalky bright silver-white papery birch tree bark with horizontal dark charcoal-black lenticel streaks and curling thin bark ribbons",
        "bark_02": "rough lower-trunk silver birch bark transitioning from peeling creamy-white papery bands into dark blackened rugged corky fissures",
        "leaf": "single isolated flat silver birch leaf blade with triangular diamond-ovate silhouette, acute pointed tip, cleanly double-serrated margins, fine pinnate veins, glossy bright green blade, and one short slender plain petiole stem at the bottom base ONLY, strictly perpendicular flat top-down view, zero woody branches or twigs anywhere on or behind the leaf blade",
        "cluster": "natural gently arching botanical branchlet of 6 bright green diamond-ovate double-serrated silver birch leaves growing naturally along alternating sides of a slender dark brown diagonal twig from lower-left to upper-right, natural organic botanical spacing with every leaf facing flat toward the camera, zero awkward stubs, zero heavy overlap",
        "spring": "fresh luminous emerald and soft yellow-green newly unfurled spring silver birch foliage",
        "autumn": "bright luminous butter-yellow and warm gold autumn silver birch leaves with subtle amber-tan speckles near the tips",
        "damaged": "mostly healthy bright green silver birch foliage with a few small faint rust-tan flecks, minor dry tip browning, and one tiny neat edge nibble",
        "fruit_flower": "pair of cylindrical scaly yellow-green and golden-brown silver birch catkins hanging side-by-side from a thin spotted twig",
        "twig_atlas": "5 separate bare slender dark chocolate-brown silver birch twigs speckled with resinous pale warts, pointed narrow dark buds, and whip-like fine side shoots",
    },
    {
        "num": 4, "slug": "japanese_maple", "name": "Japanese Maple",
        "bark_01": "smooth slender slate-gray and subtle greenish-olive japanese maple trunk bark with fine vertical stretch lines and delicate pale moss",
        "bark_02": "older gnarled japanese maple bark in warm brownish-gray tones with shallow criss-cross sinewy flutes and knot calluses",
        "leaf": "japanese maple tree leaf with 7 deeply incised slender star-shaped acuminate palmate lobes, sharply double-toothed edges, delicate feathery veins, and slender stem",
        "cluster": "graceful fan-like cluster of 6 deeply divided star-shaped japanese maple leaves arranged on a sleek burgundy-green shoot",
        "spring": "delicate coral-peach and soft chartreuse spring japanese maple leaves with pink-tinted finely serrated lobe tips",
        "autumn": "glowing ruby-crimson, magenta-scarlet, and flame-orange autumn japanese maple leaf colors with translucent crimson veins",
        "damaged": "mostly healthy original deep green-and-crimson japanese maple foliage retaining its exact summer blade colors with slight dry browning at two lobe tips, a few tiny faint tan specks, and one tiny clean margin nibble",
        "fruit_flower": "three pairs of classic boomerang-shaped winged maple seed helicopters (samaras) with plump round seed nutlets joined at the center and translucent papery coral-red wings spreading at wide obtuse angles",
        "twig_atlas": "5 separate slender smooth reddish-green and purple-brown japanese maple bare twigs arranged cleanly with tiny opposite paired winter buds",
    },
    {
        "num": 5, "slug": "sweet_cherry", "name": "Sweet Cherry",
        "bark_01": "natural raw photographic bark texture of young-to-mature sweet cherry in warm matte reddish-mahogany brown with fine horizontal fibrous grain and densely scattered short staggered corky tan-russet lenticel dashes of varied small lengths, uniform organic micro-detail across the entire frame",
        "bark_02": "natural raw photographic bark texture of aged mature sweet cherry trunk in dark weathered umber-brown and muted gray-brown with rough irregular scaly vertical bark plates, shallow dark cracked fissures, and subtle low-contrast weathered dark-russet horizontal lenticel ridges blending naturally across the entire frame",
        "leaf": "sweet cherry oval-elliptic tree leaf with acuminate pointed apex, finely crenate-serrate margin, matte-satin medium green upper surface, crisp pinnate veins, and clean slender green-brown petiole",
        "cluster": "botanical leafy sprig of 5 elongated green sweet cherry leaves along a light gray-brown woody shoot",
        "spring": "tender bronze-flushed fresh bright lime-green young spring cherry leaf tones",
        "autumn": "warm apricot-orange, golden-amber, and pinkish-crimson mottled autumn sweet cherry leaf colors",
        "damaged": "mostly healthy medium-green sweet cherry foliage with a few tiny scattered brown specks, slight dry wear on one edge, and one or two tiny neat pinholes",
        "fruit_flower": "cluster of 3 glossy deep ruby-red plump sweet cherries with taut long green slender stems and calyx cups",
        "twig_atlas": "5 separate bare chestnut-brown sweet cherry twigs with short stubby flowering spur shoots crowded with ovate golden-brown bud clusters and horizontal lenticels",
    },
    {
        "num": 6, "slug": "apple_tree", "name": "Apple Tree",
        "bark_01": "scaly flaking gray-brown apple tree bark with small irregular puzzle-like plates, curled thin scales, and powdery green lichen flecks",
        "bark_02": "gnarled orchard apple trunk bark with twisted brownish-gray flaky ridges, pruned callus rings, and pale yellowish lichen crusts",
        "leaf": "ovate apple tree leaf with rounded base, sub-acute tip, finely crenate-serrated margin, slightly rugose sunken vein network, and muted medium forest green blade",
        "cluster": "orchard apple tree sprig of 5 matte green oval leaves with downy veins attached along a spur twig",
        "spring": "uniform fresh bright yellow-green and tender crisp spring-green apple foliage evenly across the entire blade",
        "autumn": "mottled butter-yellow, warm ochre, and soft bronze-tan late-autumn apple foliage",
        "damaged": "mostly healthy medium-green apple tree foliage with a few small faint dark spots, minor dry browning at the tip, and one small neat edge nibble",
        "fruit_flower": "pair of crisp red-blushed yellow-cheeked orchard apples with woody short stem and dried green calyx blossom end",
        "twig_atlas": "5 separate bare gnarled dark gray-brown apple tree spur-bearing twigs with blunt felted grayish buds, short fruited spurs, and fine bark cracks",
    },
    {
        "num": 7, "slug": "scots_pine", "name": "Scots Pine",
        "bark_01": "upper-trunk warm fox-orange and salmon-ochre flaky scots pine bark plates shedding thin papery scales",
        "bark_02": "lower-trunk thick scots pine bark divided into deep dark brown-black vertical fissures and warm reddish-amber polygonal plates, natural raw photographic bark texture, organic dark fissures, no graphic outlines",
        "leaf": "single isolated slender V-shaped pair of two very thin hair-like bluish-green scots pine needles (needle fascicle) joined at the bottom base by a tiny narrow smooth papery tan sheath, strictly flat top-down view on pure white background, thin slender conifer needles only, zero thick straps, zero cones, zero woody branches",
        "cluster": "botanical pine branchlet cluster of radiating blue-green paired scots pine needles anchored densely on an orange-brown scaly shoot",
        "spring": "uniform fresh bright spring lime-green pine needles with subtle light tan basal sheath",
        "autumn": "mature deeper olive-green pine needles with subtle warm russet-brown needle tips",
        "damaged": "mostly healthy bluish-green scots pine needles with a few isolated light tan dry needle tips and one tiny snapped needle tip",
        "fruit_flower": "pair of asymmetrical conical matte gray-brown woody scots pine cones with raised diamond umbo scales on a scaly shoot",
        "twig_atlas": "5 separate bare rough orange-brown and grayish scots pine woody shoots studded with spiraled peg-like needle scars and sticky resinous conical brown terminal buds",
    },
    {
        "num": 8, "slug": "european_beech", "name": "European Beech",
        "bark_01": "smooth elephant-skin pale silver-gray european beech bark with subtle horizontal creases, smooth swellings, and soft velvety moss flecks",
        "bark_02": "smooth light slate-gray beech bark dotted with subtle irregular weathered pale crustose lichen patches and organic smooth gray bark grain",
        "leaf": "oval-elliptic european beech tree leaf with wavy undulate slightly repand margin, sharply parallel straight lateral veins, glossy dark-medium green blade, and short petiole",
        "cluster": "natural organic botanical branch spray of 6 wavy-edged glossy medium-green european beech leaves alternating naturally at relaxed varied angles along a gently curving slender olive-brown twig running diagonally from bottom-left to top-right, natural asymmetric spacing with crisp parallel veins facing flat top-down, zero rigid grid or artificial symmetry",
        "spring": "uniform luminous chartreuse-lime and fresh bright emerald spring beech leaf color all the way to the wavy margins",
        "autumn": "rich burnished copper-orange, warm russet-tan, and golden amber-brown autumn beech foliage",
        "damaged": "mostly healthy glossy green european beech foliage with a few small faint brown specks between the veins, minor dry wear on one wavy edge, and one tiny clean pinhole",
        "fruit_flower": "splitting four-valved spiky bristly reddish-brown european beech mast cupule revealing smooth shiny triangular mahogany beechnuts",
        "twig_atlas": "5 separate slender zigzagging olive-brown european beech twigs carrying iconic long needle-sharp spindle-shaped copper-brown cross-hatched winter buds",
    },
    {
        "num": 9, "slug": "ginkgo_biloba", "name": "Ginkgo Biloba",
        "bark_01": "ash-gray corky ridged ginkgo biloba bark with interlacing irregular vertical furrows and pale dusty grey ridges",
        "bark_02": "mature ginkgo trunk bark with deep dark gray-brown blocky furrowed fissures and rough spongy corky bark crests",
        "leaf": "distinctive fan-shaped two-lobed ginkgo biloba leaf with fine dichotomous radiating parallel veins, wavy upper edge, central notch, and long slender petiole stem",
        "cluster": "spur-shoot cluster of 5 bright green fan-shaped ginkgo biloba leaves radiating from a gnarled stubby spur branch",
        "spring": "luminous soft apple-green and fresh pale yellow-green spring ginkgo fan leaves",
        "autumn": "famous uniform dazzling pure canary-gold and saffron-yellow autumn ginkgo leaf color",
        "damaged": "mostly healthy bright green ginkgo biloba fan leaf with a few tiny faint tan-brown flecks, slight dry browning at one upper rim edge, and one tiny neat edge notch",
        "fruit_flower": "pair of round smooth apricot-orange plum-like ginkgo seeds coated in silvery bloom hanging on long green stalks",
        "twig_atlas": "5 separate pale grayish-tan ginkgo twigs with prominent cylindrical short spur shoots covered in tight circular bud-scale rings and blunt conical buds",
    },
    {
        "num": 10, "slug": "southern_magnolia", "name": "Southern Magnolia",
        "bark_01": "smooth brownish-gray southern magnolia bark textured with close small knobby lenticel scales and thin pale lichen patches",
        "bark_02": "mature magnolia trunk bark broken into small firm gray-brown appressed scales and shallow dark cracks",
        "leaf": "large thick leathery oblong-ovate southern magnolia leaf with rich medium-dark emerald-olive evergreen upper blade with clearly visible deep green albedo (never pure black), pale yellow midrib, and smooth entire margin",
        "cluster": "natural asymmetric woody magnolia branchlet running diagonally from bottom-left to upper-right holding 5 broad leathery oblong-ovate southern magnolia leaves in rich bright medium-emerald green with clearly visible vibrant green blade color (never black or silhouette-dark), pale yellow-green midribs, leaves spaced naturally at varied organic angles facing flat toward the camera, zero artificial starburst or wheel pattern",
        "spring": "fresh lustrous jade-green and brighter emerald young magnolia foliage tones with glossy specular cuticle",
        "autumn": "seasoned medium-dark olive-emerald evergreen magnolia foliage with subtle warm bronze-amber mottling inside the blade, flat uncurled full silhouette",
        "damaged": "mostly healthy glossy deep emerald-green southern magnolia foliage with a few small faint tan-gray spots, slight dry wear on one margin spot, and one small neat edge nibble",
        "fruit_flower": "large dramatic symmetrical top-down open creamy-white waxy southern magnolia blossom with broad cup-shaped petals and central golden stamen ring",
        "twig_atlas": "5 separate stout woody magnolia twigs wrapped in silky rusty-bronze velvety hairs on young tips, large half-moon leaf scars, and ring-like stipule scars",
    },
    {
        "num": 11, "slug": "weeping_willow", "name": "Weeping Willow",
        "bark_01": "deeply netted dark gray-brown weeping willow bark with coarse interlacing diamond-shaped rough corky ridges",
        "bark_02": "craggy old weeping willow trunk bark in muted charcoal-brown with heavy braided vertical ridges and mossy damp grooves",
        "leaf": "long narrow ribbon-like lanceolate weeping willow leaf tapering to a fine curved point, finely serrulate edges, and matte yellow-green surface",
        "cluster": "graceful drooping golden-yellow slender willow stem carrying 9 narrow lance-shaped green weeping willow leaves along both sides",
        "spring": "bright glowing chartreuse-lime spring weeping willow foliage on vivid yellow-green flexible shoots",
        "autumn": "soft golden-lemon yellow and pale olive-gold autumn weeping willow leaves",
        "damaged": "mostly healthy yellow-green weeping willow leaves with a few tiny scattered orange-brown rust flecks, slight dry tip browning, and one tiny clean margin nibble",
        "fruit_flower": None,
        "twig_atlas": "5 separate very slender flexible golden-amber and yellow-olive pendulous weeping willow shoots with small flattened single-scale appressed buds",
    },
    {
        "num": 12, "slug": "black_walnut", "name": "Black Walnut",
        "bark_01": "dark chocolate-gray black walnut tree bark with thick intersecting diamond-patterned coarse ridges and deep V-shaped fissures",
        "bark_02": "rugged old black walnut trunk bark in dark charcoal-brown with bold broken blocky ribs and faint pale gray lichen",
        "leaf": "lance-ovate acute black walnut leaflet with asymmetric rounded base, finely serrate teeth, yellowish midrib, and rich warm medium-green matte blade",
        "cluster": "pinnate compound black walnut leaf spray with 9 pointed serrated green leaflets arranged neatly in opposite pairs along a central green rachis stem",
        "spring": "fresh vibrant lime-yellow-green spring black walnut leaflets with soft bronze-tinted shoot stem",
        "autumn": "clear warm sulfur-yellow and butterscotch-gold autumn black walnut leaflets with warm brown stem",
        "damaged": "mostly healthy medium-green black walnut leaflets with a few small scattered brown spots, minor dry edge wear on one tooth, and one tiny neat pinhole",
        "fruit_flower": "pair of round pebble-textured lime-green husked black walnuts next to a half-split dark corrugated hard walnut shell",
        "twig_atlas": "5 separate stout grayish-brown black walnut twigs featuring pale three-lobed shield-shaped woody bark leaf scars and fuzzy tan terminal buds",
    },
    {
        "num": 13, "slug": "horse_chestnut", "name": "Horse Chestnut",
        "bark_01": "grayish-brown flaky horse chestnut bark shedding large thin rounded papery scales with occasional fine spiral twist",
        "bark_02": "mature dark taupe-gray horse chestnut trunk bark with scaly shaggy plates peeling downward and warm orange inner-bark hints",
        "leaf": "single broad obovate wedge-shaped horse chestnut leaflet with coarse irregular double teeth, deeply impressed feather veins, and dark green matte texture",
        "cluster": "iconic large 7-leaflet palmately compound horse chestnut leaf fan radiating cleanly from one stout green petiole stem",
        "spring": "fresh tender bright spring-green palmate horse chestnut leaves with pale downy veins",
        "autumn": "dramatic mottled burnt-amber, rusty orange-brown, and golden-ochre autumn horse chestnut foliage with russet-brown edges",
        "damaged": "mostly healthy dark-green horse chestnut leaves with a few small faint rusty-brown flecks near the margin, slight dry browning at two tooth tips, and one small neat insect nibble",
        "fruit_flower": "spiky bright-green round horse chestnut burr capsule split open in studio overhead view showing a mirror-glossy dark mahogany brown conker seed",
        "twig_atlas": "5 separate stout pale brown horse chestnut twigs topped by oversized glossy mahogany-red resinous sticky winter buds and large horseshoe-shaped nail-dot leaf scars",
    },
    {
        "num": 14, "slug": "olive_tree", "name": "Olive Tree",
        "bark_01": "gnarled twisted silvery ash-gray olive tree bark deeply fluted into sinewy braided folds and tight weathered fissures",
        "bark_02": "ancient olive tree trunk bark with knotted pale taupe-gray swirling burls, flaky thin grey patches, and dry longitudinal cracks",
        "leaf": "narrow oblong-lanceolate olive tree leaf with leathery muted gray-green dusty sage upper surface, smooth rolled edge, pale central rib, and tiny pointed mucro tip",
        "cluster": "opposite-paired botanical olive twig bearing 8 narrow dusty silver-sage green leathery olive leaves along a woody pale gray stem",
        "spring": "fresher brighter olive-sage green new spring shoots and slightly glossier young olive leaves",
        "autumn": "weathered darker slate-olive and muted dusty sage evergreen olive leaves with faint warm tan tips",
        "damaged": "mostly healthy dusty silver-sage green olive leaves with a few small faint dark spots, slight dry tip wear, and one tiny clean edge nibble",
        "fruit_flower": "short leafy olive branchlet holding plump smooth oval unripe green and glossy deep purple-black ripe olives",
        "twig_atlas": "5 separate bare pale ash-gray knobbly olive tree twigs with fine angular 4-sided young shoots, paired opposite bud nodes, and weathered grey wood",
    },
    {
        "num": 15, "slug": "quaking_aspen", "name": "Quaking Aspen",
        "bark_01": "smooth chalky creamy-white quaking aspen bark punctuated by dramatic black diamond-shaped eye knots and dark horizontal healed scars",
        "bark_02": "lower-trunk pale greenish-white quaking aspen bark transitioning into dark charcoal rough corky ridges around the base",
        "leaf": "nearly circular orbicular quaking aspen leaf with sudden short pointed tip, fine rounded scalloped teeth, matte green blade, and long flattened slender petiole",
        "cluster": "natural asymmetric botanical branchlet running diagonally from bottom-left to top-right with 6 round scalloped bright green quaking aspen leaves on slender petioles arranged organically along both sides of a slender reddish-brown twig, natural irregular spacing with flat top-down leaf blades, zero circular wheel or radial spoke symmetry",
        "spring": "delicate fresh lime-yellow-green translucent spring quaking aspen foliage",
        "autumn": "vivid radiant bright-gold and brilliant amber-yellow autumn quaking aspen leaves with warm orange blush",
        "damaged": "mostly healthy bright green quaking aspen leaves with a few tiny scattered dark spots, faint dry browning on one edge, and one small neat round edge nibble",
        "fruit_flower": None,
        "twig_atlas": "5 separate bare smooth glossy reddish-brown quaking aspen twigs with shiny sharp-pointed slightly inward-curved dark amber winter buds",
    },
    {
        "num": 16, "slug": "american_sycamore", "name": "American Sycamore",
        "bark_01": "camouflage mottled exfoliating sycamore bark shedding brown flaky outer plates to reveal smooth patches of creamy-white, pale olive, and buff bark",
        "bark_02": "naturally mottled exfoliating lower-middle sycamore trunk bark with organic irregular flaking patches of slate gray-brown, warm buff, pale cream, and soft sage-olive bark",
        "leaf": "very broad 3-to-5 lobed maple-like sycamore leaf with coarse sharp triangular marginal teeth, sunken palmate veins, and firm bright green blade",
        "cluster": "natural single uncrossed organic zigzagging buff-tan woody sycamore branchlet running diagonally from bottom-left to upper-right bearing 4 large 3-to-5 lobed coarse-toothed bright green sycamore leaves alternating naturally along its sides, crisp palmate veins facing flat top-down, single continuous natural stem with zero crossed X-shaped sticks or radial symmetry",
        "spring": "fresh bright yellow-green young spring sycamore leaves with soft bright yellow-green veins",
        "autumn": "cohesive rich warm golden-amber and burnished copper-ochre autumn sycamore leaves blended smoothly and naturally across the entire blade",
        "damaged": "mostly healthy bright green sycamore leaf with a few small faint tan-brown spots near the veins, slight dry browning at two tooth tips, and one small neat edge nibble",
        "fruit_flower": "pair of round fuzzy buff-tan bristly spherical american sycamore buttonball seed heads hanging on thin fibrous stalks",
        "twig_atlas": "5 separate bare pale tan-brown zigzagging sycamore twigs encircled by complete stipule ring scars and smooth conical reddish buds",
    },
    {
        "num": 17, "slug": "coast_redwood", "name": "Coast Redwood",
        "bark_01": "thick fibrous deeply grooved cinnamon-reddish-brown coast redwood bark with long stringy vertical cords and dark shadowed crevices",
        "bark_02": "aged redwood trunk bark with spongy chunky rust-sienna fibrous ribs, weathered silvered outer ridges, and deep longitudinal channels",
        "leaf": "single crisp flat evergreen coast redwood needle shoot segment with dense fine linear rich forest-green needles along a slender brown-green central stem",
        "cluster": "flat feathery two-ranked spray of stiff dark green coast redwood needles arranged cleanly in flat opposite rows along slender green-and-brown shoots",
        "spring": "bright vivid fresh spring-lime green young redwood needle shoots flushing softly at the branch tips",
        "autumn": "rich deep evergreen forest-green coast redwood sprays accented cleanly with subtle warm rusty-bronze older basal needles",
        "damaged": "mostly healthy deep green coast redwood needle spray with a few isolated light tan sun-tipped needles and two tiny missing needle tips",
        "fruit_flower": "small compact cluster of oval woody reddish-brown wrinkled-scale coast redwood seed cones on a scaled stalk",
        "twig_atlas": "5 separate bare reddish-cinnamon shredded-fibrous coast redwood bare twigs and small woody branchlets with persistent brown bud scales",
    },
    {
        "num": 18, "slug": "english_holly", "name": "English Holly",
        "bark_01": "smooth pale silvery-gray english holly bark with delicate vertical pale wart-like lenticels and faint moss speckles",
        "bark_02": "mature slate-gray english holly trunk bark with tiny irregular corky blisters, shallow hairline cracks, and pale green powdery lichen",
        "leaf": "rich medium-dark emerald green evergreen english holly leaf with wavy undulating leathery blade, sharp rigid spine teeth along both margins, and pale central vein",
        "cluster": "rich medium-dark emerald green evergreen english holly twig holding 6 spiny undulating leathery holly leaves cleanly spread against white",
        "spring": "brighter glossy apple-emerald young holly leaves with vibrant green-edged marginal spines and uniform rich green color across the entire blade",
        "autumn": "mature rich dark forest-emerald evergreen holly leaves with subtle warm bronze edge tinges",
        "damaged": "mostly healthy glossy emerald english holly foliage with one or two subtle pale leaf-miner flecks, a few tiny dark specks, and one slightly blunted spine tip",
        "fruit_flower": "tight cluster of shiny bright scarlet-crimson round english holly berries nestled along a greenish-brown woody stem",
        "twig_atlas": "5 separate bare dull greenish-gray and matte brown english holly twigs with small pointed alternate winter buds and raised crescent leaf scars",
    },
    {
        "num": 19, "slug": "sweet_orange", "name": "Sweet Orange",
        "bark_01": "smooth grayish-brown citrus orange tree bark patterned with pale fine vertical striations and tiny moss spots",
        "bark_02": "older citrus trunk bark in muted warm taupe-gray with shallow twisted longitudinal cracks and faint powdery greenish lichen",
        "leaf": "single isolated glossy elliptical evergreen citrus leaf blade with smooth subtly crenate margin, crisp central midrib, vibrant rich green surface, and one simple narrow petiole stem at the bottom base only, strictly ONE single leaf blade only, zero extra leaflets, zero side leaves, zero branches or twigs",
        "cluster": "clean evergreen citrus branch spray of 6 glossy vibrant emerald-green elliptical leaves with small winged petioles along a green-streaked woody stem, pure green foliage only with no fruit or flowers",
        "spring": "bright fresh luminous citrus-lime green tender young flush leaves alongside deeper green stems",
        "autumn": "rich deep glossy evergreen citrus foliage with subtle warm olive-green maturation",
        "damaged": "mostly healthy glossy green citrus foliage with a faint thin silvery leaf-miner mark, a few tiny brown specks, slight tip dryness, and one small clean margin nibble",
        "fruit_flower": "ripe dimpled pebbled bright tangerine-orange citrus fruit nestled with a crisp five-petaled fragrant creamy-white orange blossom",
        "twig_atlas": "5 separate smooth green-streaked gray-tan citrus orange twigs armed with short stiff sharp axillary thorns and tiny round buds",
    },
    {
        "num": 20, "slug": "jacaranda", "name": "Jacaranda",
        "bark_01": "thin light gray-brown scaly jacaranda bark forming fine vertical flaky strips and smooth pale grayish patches",
        "bark_02": "mature pale taupe jacaranda trunk bark with shallow netted scaly furrows and subtle warm ochre under-bark cracks",
        "leaf": "single tiny pointed oval jacaranda pinna leaflet in delicate medium fern-green with crisp tiny midrib",
        "cluster": "intricate fern-like bipinnately compound jacaranda frond with delicate opposite feathered sub-branches packed with tiny bright green leaflets",
        "spring": "luminous soft spring-mint and bright fresh fern-green tender jacaranda frond foliage",
        "autumn": "cohesive warm golden-yellow and rich amber-ochre autumn jacaranda leaflets evenly colored across the frond",
        "damaged": "mostly healthy bright green jacaranda frond with a few lightly yellowed leaflets, tiny scattered tan flecks, and two or three small gaps where single leaflets fell",
        "fruit_flower": "lush cluster of bell-shaped trumpet violet-lavender and periwinkle-blue jacaranda flowers on delicate green calyxes",
        "twig_atlas": "5 separate light olive-tan slender woody jacaranda twigs with raised circular opposite leaf scars, faint lenticels, and smooth grey bark",
    },
    {
        "num": 21, "slug": "fig_tree", "name": "Fig Tree",
        "bark_01": "smooth medium silvery-ash gray fig tree bark with horizontal knobby growth rings and pale powdery texture",
        "bark_02": "smooth light putty-gray mediterranean fig trunk bark marked by twisting shallow fissures and pale warty lenticels",
        "leaf": "large rough-matte deep 5-lobed fig tree leaf with rounded finger sinuses, wavy crenate margins, thick pale yellow radiating veins, and stout green petiole",
        "cluster": "stout woody fig branchlet holding 4 large bold 5-lobed deep green rough-textured fig leaves cleanly separated",
        "spring": "bright fresh verdant grass-green young spring fig leaf colors with pale yellow-white veins",
        "autumn": "rich warm golden-yellow and rusty amber-ochre autumn fig foliage blended naturally across the entire blade with subtle mottled spots",
        "damaged": "mostly healthy deep green fig leaf with a few small scattered rust-brown flecks, minor dry browning along one lobe tip, and one or two tiny insect pinholes",
        "fruit_flower": "pair of teardrop-shaped ripe figs — one dusty deep violet-purple and one chartreuse-green — with characteristic basal stem and red ostiole eye",
        "twig_atlas": "5 separate stout putty-gray smooth fig tree twigs featuring prominent green-tan pointed conical terminal buds and complete encircling stipule rings",
    },
    {
        "num": 22, "slug": "sweetgum", "name": "Sweetgum",
        "bark_01": "deeply furrowed brownish-gray sweetgum bark with narrow interlacing corky vertical ridges and dark crevices",
        "bark_02": "corky-winged sweetgum trunk bark with bold rugged dark ash-gray ridges and warm brownish flaky fissures",
        "leaf": "classic symmetrical 5-pointed star-shaped sweetgum leaf with fine regularly saw-toothed edges, glossy bright green surface, and long slender petiole",
        "cluster": "botanical twig holding 5 glossy star-shaped 5-lobed sweetgum leaves cleanly fanned out on long stems",
        "spring": "bright crisp emerald-lime fresh spring sweetgum star-leaf foliage",
        "autumn": "rich naturally blended autumn sweetgum foliage transitioning smoothly through warm crimson-red, burnt orange, and deep golden-amber across the blade",
        "damaged": "mostly healthy glossy green sweetgum star leaf with faint reddish-brown speckles, slight dry browning at two star tips, and one small clean pinhole",
        "fruit_flower": "pair of iconic spherical woody dark-brown spiky horned sweetgum gumball seed pods with open chambers on slender stalks",
        "twig_atlas": "5 separate gray-brown sweetgum twigs featuring characteristic rough corky longitudinal wing ridges sprouting along thin woody shoots and glossy brown buds",
    },
    {
        "num": 23, "slug": "eucalyptus", "name": "Eucalyptus",
        "bark_01": "smooth creamy-white and pale slate-gray eucalyptus bark peeling in long curled warm tan and rust-brown vertical ribbons",
        "bark_02": "ribbon-shedding blue-gum eucalyptus bark showing patches of pastel powdery blue-gray, cream, olive, and tattered reddish-brown bark strips",
        "leaf": "long curved sickle-shaped lanceolate blue-gum eucalyptus leaf with waxy powdery glaucous blue-green blade, prominent cream midrib, and yellow petiole",
        "cluster": "pendulous reddish-tinted shoot bearing 6 sickle-curved waxy silver-blue-green eucalyptus leaves arranged cleanly without overlap",
        "spring": "uniform fresh silvery blue-sage and soft seafoam-green juvenile-to-adult eucalyptus foliage evenly across the entire blade",
        "autumn": "mature deep glaucous teal-olive eucalyptus leaves with subtle warm copper-rose edge blushes while staying evergreen",
        "damaged": "mostly healthy waxy silver-blue-green eucalyptus foliage with a few small faint reddish-tan spots, slight dry tip wear, and one small neat edge nibble",
        "fruit_flower": "bell-shaped woody ridged waxy blue-gray eucalyptus gum-nut seed capsules beside a fluffy creamy-white eucalyptus stamen blossom",
        "twig_atlas": "5 separate slightly angular reddish-amber and frosted silver-gray eucalyptus bare woody shoots with smooth peeling thin bark shreds",
    },
    {
        "num": 24, "slug": "pomegranate", "name": "Pomegranate",
        "bark_01": "thin twisting brownish-gray pomegranate tree bark breaking into shallow flaky longitudinal strips",
        "bark_02": "gnarled aged pomegranate trunk bark with spiraled dusty gray-brown flaky ribs and pale ochre inner cracks",
        "leaf": "small glossy narrow oblong-lanceolate pomegranate leaf with smooth entire edge, prominent pale midrib, and rich bright-green waxy sheen",
        "cluster": "opposite-clustered pomegranate twig packed neatly with small glossy bright-green oblong leaves and tiny reddish stems",
        "spring": "young coppery-bronze-tinged glossy bright fresh lime-green spring pomegranate foliage",
        "autumn": "bright luminous golden-yellow and warm lemon-amber autumn pomegranate leaves",
        "damaged": "mostly healthy glossy bright-green pomegranate foliage with a few tiny dark leaf specks, faint yellowing along one edge, and one tiny edge nibble",
        "fruit_flower": "leathery ruby-crimson ripe pomegranate fruit displaying its prominent six-pointed calyx crown beside a crinkled bright vermilion-scarlet pomegranate flower",
        "twig_atlas": "5 separate bare slender pale gray-brown subtly four-angled pomegranate twigs tipped with short spine-like spur shoots and tiny red buds",
    },
    {
        "num": 25, "slug": "japanese_cedar", "name": "Japanese Cedar",
        "bark_01": "reddish cinnamon-brown stringy fibrous japanese cedar sugi bark peeling in long neat vertical strips",
        "bark_02": "deeply fluted dark russet-brown sugi cedar trunk bark with long thick vertical bark cords and weathered silvered ridges",
        "leaf": "short curved awl-shaped bright forest-green japanese cedar needle sprig spirally clasping a central green shoot",
        "cluster": "feathery botanical branchlet of spirally arranged curved awl-like bright deep green japanese cedar shoots branching cleanly",
        "spring": "vivid bright fresh emerald and pale lime-green newly flushed spring japanese cedar tip shoots",
        "autumn": "warm coppery-bronze and deep russet-olive winter-kissed evergreen japanese cedar needles retaining clean green inner core",
        "damaged": "mostly healthy bright deep green japanese cedar needle shoots with a few sparse tan-brown dry needle tips and one minor snapped tip",
        "fruit_flower": "cluster of spherical woody rosette-scaled cinnamon-brown japanese cedar cones with pointed upturned scale tips on scaly green shoots",
        "twig_atlas": "5 separate bare cinnamon-reddish-brown flaking sugi cedar twigs studded with persistent spiraled woody needle bases",
    },
]


def http_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:2000]}") from exc


def server_up(base: str) -> bool:
    try:
        http_json(f"{base}/system_stats", timeout=3)
        return True
    except Exception:
        return False


def ensure_server(base: str):
    if server_up(base):
        return None, None
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    py_exe = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
    extra_args = shlex.split(os.environ.get("COMFYUI_EXTRA_ARGS", ""), posix=(os.name != "nt"))
    cmd = [
        py_exe,
        MAIN_PY,
        "--listen",
        host,
        "--port",
        str(port),
        "--disable-auto-launch",
        *(extra_args if extra_args else ["--fast", "fp8_matrix_mult", "cublas_ops"]),
    ]
    log_fh = open(SERVER_LOG, "w", encoding="utf-8")
    popen_kwargs = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        cmd,
        cwd=COMFY_ROOT,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        **popen_kwargs,
    )
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            log_fh.flush()
            raise RuntimeError(f"ComfyUI exited early rc={proc.returncode}")
        if server_up(base):
            print("[25trees] ComfyUI started & ready", flush=True)
            return proc, log_fh
        time.sleep(2.0)
    raise RuntimeError("ComfyUI did not start within 180s")


def submit_graph(base: str, graph: dict, prefix_tag: str) -> tuple[str, float]:
    t0 = time.time()
    resp = http_json(f"{base}/prompt", {"prompt": graph, "client_id": "trees25_batch"})
    if resp.get("node_errors"):
        raise RuntimeError(f"Prompt validation failed ({prefix_tag}): {json.dumps(resp)[:1500]}")
    pid = resp.get("prompt_id")
    if not pid:
        raise RuntimeError(f"Missing prompt_id ({prefix_tag}): {resp}")
    return pid, t0


def wait_graph(base: str, pid: str, prefix_tag: str, t0: float, timeout_s: int = 600) -> tuple[dict, float]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        hist = http_json(f"{base}/history/{pid}")
        entry = hist.get(pid)
        if entry:
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                msgs = [str(m) for m in st.get("messages", [])]
                raise RuntimeError(f"Execution error ({prefix_tag}):\n" + "\n".join(msgs[-15:]))
            if st.get("completed", False) or entry.get("outputs"):
                return entry.get("outputs", {}), round(time.time() - t0, 2)
        time.sleep(0.25)
    raise RuntimeError(f"Timed out after {timeout_s}s waiting for {prefix_tag}")


def run_graph(base: str, graph: dict, prefix_tag: str, timeout_s: int = 600) -> tuple[dict, float]:
    pid, t0 = submit_graph(base, graph, prefix_tag)
    return wait_graph(base, pid, prefix_tag, t0, timeout_s=timeout_s)


def move_output_image(outputs: dict, nid: str, dest_path: str) -> str:
    imgs = outputs.get(nid, {}).get("images") or []
    if not imgs:
        raise RuntimeError(f"Missing output node {nid} in outputs: {list(outputs.keys())}")
    info = imgs[0]
    src = os.path.join(OUTPUT_DIR, info.get("subfolder", ""), info["filename"])
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Output PNG missing on disk: {src}")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    shutil.move(src, dest_path)
    return dest_path


def remove_output_node_file(outputs: dict, nid: str):
    imgs = outputs.get(nid, {}).get("images") or []
    for info in imgs:
        p = os.path.join(OUTPUT_DIR, info.get("subfolder", ""), info["filename"])
        if os.path.exists(p):
            os.remove(p)


def asset_complete(folder: str, base_prefix: str, *, is_bark: bool, raw_cache_path: str | None = None) -> bool:
    if is_bark:
        req = [
            f"{base_prefix}_Color.png",
            f"{base_prefix}_NormalGL.png",
            f"{base_prefix}_Roughness.png",
            f"{base_prefix}_Displacement.png",
            os.path.join("preview", "tile_2x2.png"),
        ]
    else:
        req = [
            f"{base_prefix}_Color.png",
            f"{base_prefix}_Alpha.png",
            f"{base_prefix}_NormalGL.png",
            f"{base_prefix}_Roughness.png",
            f"{base_prefix}_Displacement.png",
            f"{base_prefix}_Translucency.png",
        ]
    for rel in req:
        p = os.path.join(folder, rel)
        if not os.path.isfile(p) or os.path.getsize(p) < 1024:
            return False
    if raw_cache_path is not None:
        if not os.path.isfile(raw_cache_path) or os.path.getsize(raw_cache_path) < 1024:
            return False
    return True


def load_wf(name: str) -> dict:
    with open(os.path.join(WORKFLOWS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _check_bark_quality(color_path: str, normal_path: str) -> dict:
    """Measure local-adjacent seam continuity and true gradient-reflection symmetry for generated bark."""
    small = np.asarray(Image.open(color_path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32)
    s0 = small - small.mean()
    hx = s0[:, 1:, :] - s0[:, :-1, :]
    hy = s0[1:, :, :] - s0[:-1, :, :]
    hp_mir_h = float(np.sum(hx * (-hx[:, ::-1, :])) / (float(np.sum(hx * hx)) + 1e-6))
    hp_mir_v = float(np.sum(hy * (-hy[::-1, :, :])) / (float(np.sum(hy * hy)) + 1e-6))

    full = np.asarray(Image.open(color_path).convert("RGB"), dtype=np.float32)
    h_edge = float(np.abs(full[:, 0, :] - full[:, -1, :]).mean())
    v_edge = float(np.abs(full[0, :, :] - full[-1, :, :]).mean())
    local_h = 0.5 * float(np.abs(full[:, 1, :] - full[:, 0, :]).mean() + np.abs(full[:, -1, :] - full[:, -2, :]).mean())
    local_v = 0.5 * float(np.abs(full[1, :, :] - full[0, :, :]).mean() + np.abs(full[-1, :, :] - full[-2, :, :]).mean())
    fh = h_edge / max(local_h, 0.5)
    fv = v_edge / max(local_v, 0.5)

    narr = np.asarray(Image.open(normal_path).convert("RGB"), dtype=np.float32)
    nh_edge = float(np.abs(narr[:, 0, :] - narr[:, -1, :]).mean())
    nv_edge = float(np.abs(narr[0, :, :] - narr[-1, :, :]).mean())
    local_nh = 0.5 * float(np.abs(narr[:, 1, :] - narr[:, 0, :]).mean() + np.abs(narr[:, -1, :] - narr[:, -2, :]).mean())
    local_nv = 0.5 * float(np.abs(narr[1, :, :] - narr[0, :, :]).mean() + np.abs(narr[-1, :, :] - narr[-2, :, :]).mean())
    nh = nh_edge / max(local_nh, 0.5)
    nv = nv_edge / max(local_nv, 0.5)

    max_color_seam = max(fh, fv)
    max_norm_seam = max(nh, nv)
    max_mir = max(hp_mir_h, hp_mir_v)
    score = max_color_seam + 0.5 * max_norm_seam + 3.0 * max(0.0, max_mir - 0.15)
    ok = (max_color_seam <= 1.55) and (max_norm_seam <= 1.80) and (max_mir <= 0.25)
    return {
        "h_seam": round(fh, 3),
        "v_seam": round(fv, 3),
        "nh": round(nh, 3),
        "nv": round(nv, 3),
        "h_mir": round(hp_mir_h, 3),
        "v_mir": round(hp_mir_v, 3),
        "ok": ok,
        "score": round(score, 4),
    }


def _write_disp8_input(disp16_path: str, out_input_path: str) -> str:
    """Convert a 16-bit displacement PNG to 8-bit grayscale for safe ComfyUI LoadImage loading."""
    d16 = np.asarray(Image.open(disp16_path), dtype=np.uint16)
    if d16.ndim == 3:
        d16 = d16[..., 0]
    d8 = (d16 >> 8).astype(np.uint8)
    os.makedirs(os.path.dirname(out_input_path), exist_ok=True)
    Image.fromarray(d8, mode="L").save(out_input_path)
    return out_input_path


def generate_bark(base: str, species: dict, idx: int, out_dir: str, steps: int = 20) -> dict:
    assert idx in (1, 2)
    tree_dir = os.path.join(out_dir, f"{species['num']:02d}_{species['slug']}")
    part = f"bark_{idx:02d}"
    folder = os.path.join(tree_dir, part)
    base_prefix = f"{species['slug']}_{part}_2k"
    if asset_complete(folder, base_prefix, is_bark=True):
        return {"skipped": True, "path": folder}

    base_seed = BASE_SEED + species["num"] * 100 + idx
    prompt = species["bark_01"] if idx == 1 else species["bark_02"]
    file_map = {
        "90": f"{base_prefix}_Color.png",
        "91": f"{base_prefix}_NormalGL.png",
        "92": f"{base_prefix}_Displacement.png",
        "93": f"{base_prefix}_Roughness.png",
        "94": os.path.join("preview", "tile_2x2.png"),
    }

    best_score = float("inf")
    best_qa = None
    best_seed = base_seed
    total_elapsed = 0.0
    cand_dir = os.path.join(folder, ".retry_tmp")

    try:
        for attempt in range(3):
            attempt_seed = base_seed + attempt * 7919
            g = load_wf("flux2_dev_pbr_2k_native_api.json")
            g["11"]["inputs"]["prompt"] = prompt
            g["11"]["inputs"]["sampling_mode.seed"] = attempt_seed
            if "200" in g:
                g["200"]["inputs"]["seed"] = attempt_seed
            g["15"]["inputs"]["noise_seed"] = attempt_seed
            g["17"]["inputs"]["steps"] = steps
            if "28" in g:
                g["28"]["inputs"]["noise_seed"] = (attempt_seed + 1) & 0x7FFFFFFF
            if "74" in g and "size" in g["74"].get("inputs", {}):
                g["74"]["inputs"]["size"] = 2048
            g["80"]["inputs"]["flip_y"] = False

            tag = f"tb_{species['num']:02d}_{part}_a{attempt}"
            for nid, m in [("90", "Color"), ("91", "NormalGL"), ("92", "Displacement"), ("93", "Roughness"), ("94", "tile2x2")]:
                g[nid]["inputs"]["filename_prefix"] = f"{tag}_{m}"

            outputs, elapsed = run_graph(base, g, tag)
            total_elapsed += elapsed

            shutil.rmtree(cand_dir, ignore_errors=True)
            for nid, rel_path in file_map.items():
                move_output_image(outputs, nid, os.path.join(cand_dir, rel_path))

            qa = _check_bark_quality(
                os.path.join(cand_dir, file_map["90"]),
                os.path.join(cand_dir, file_map["91"]),
            )
            if qa["score"] < best_score:
                best_score = qa["score"]
                best_qa = qa
                best_seed = attempt_seed
                for rel_path in file_map.values():
                    dst = os.path.join(folder, rel_path)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(cand_dir, rel_path), dst)

            if qa["ok"]:
                break
            print(
                f"  [{species['num']:02d} {species['slug']}] {part} retry attempt={attempt + 1} "
                f"(seed={attempt_seed}) h_seam={qa['h_seam']} v_seam={qa['v_seam']} h_mir={qa['h_mir']} v_mir={qa['v_mir']}",
                flush=True,
            )
    finally:
        shutil.rmtree(cand_dir, ignore_errors=True)

    print(
        f"  [{species['num']:02d} {species['slug']}] {part} 2K NATIVE DONE in {round(total_elapsed, 1):.1f}s "
        f"(seed={best_seed}, h_seam={best_qa['h_seam']}, v_seam={best_qa['v_seam']}, h_mir={best_qa['h_mir']}, v_mir={best_qa['v_mir']})",
        flush=True,
    )
    return {"elapsed_sec": round(total_elapsed, 2), "seed": best_seed, "path": folder, "qa": best_qa}


def submit_cutout_master(
    base: str,
    species: dict,
    part: str,
    prompt: str,
    res_size: int,
    seed: int,
    *,
    subfolder: str | None = None,
    save_raw_cache: bool = False,
    twig_atlas_prompt: bool = False,
    out_dir: str,
    steps: int = 20,
) -> dict:
    tree_dir = os.path.join(out_dir, f"{species['num']:02d}_{species['slug']}")
    cache_dir = os.path.join(tree_dir, ".cache")
    folder = os.path.join(tree_dir, part, subfolder) if subfolder else os.path.join(tree_dir, part)
    name_mid = f"{part}_{subfolder}" if subfolder else part
    base_prefix = f"{species['slug']}_{name_mid}_2k"
    raw_cache_path = os.path.join(cache_dir, f"{part}_summer_raw_2048.png") if save_raw_cache else None

    if asset_complete(folder, base_prefix, is_bark=False, raw_cache_path=raw_cache_path):
        return {"skipped": True, "path": folder, "raw_cache": raw_cache_path}

    g = load_wf("flux2_dev_pbr_2k_native_transparent_api.json")
    g["11"]["inputs"]["prompt"] = prompt
    g["11"]["inputs"]["sampling_mode.seed"] = seed
    if twig_atlas_prompt:
        g["11"]["inputs"]["system_prompt"] = TWIG_ATLAS_SYSTEM_PROMPT
    g["15"]["inputs"]["noise_seed"] = seed
    g["17"]["inputs"]["steps"] = steps
    if "74" in g and "size" in g["74"].get("inputs", {}):
        g["74"]["inputs"]["size"] = res_size
    g["80"]["inputs"]["flip_y"] = False

    tag = f"tb_{species['num']:02d}_{name_mid}"
    for nid, m in [("90", "Color"), ("95", "Alpha"), ("91", "NormalGL"), ("92", "Displacement"), ("93", "Roughness"), ("98", "Translucency")]:
        if nid in g:
            g[nid]["inputs"]["filename_prefix"] = f"{tag}_{m}"

    if save_raw_cache:
        g["96"] = {
            "class_type": "SaveImage",
            "_meta": {"title": "Save Raw 2048 Master"},
            "inputs": {"images": ["8", 0], "filename_prefix": f"{tag}_raw2048"},
        }

    pid, t0 = submit_graph(base, g, tag)
    return {
        "skipped": False,
        "pid": pid,
        "t0": t0,
        "tag": tag,
        "species": species,
        "name_mid": name_mid,
        "seed": seed,
        "folder": folder,
        "base_prefix": base_prefix,
        "save_raw_cache": save_raw_cache,
        "raw_cache_path": raw_cache_path,
    }


def finalize_cutout_master(base: str, job: dict) -> dict:
    if job.get("skipped"):
        return {"skipped": True, "path": job["path"], "raw_cache": job["raw_cache"]}
    outputs, elapsed = wait_graph(base, job["pid"], job["tag"], job["t0"])
    folder = job["folder"]
    base_prefix = job["base_prefix"]
    move_output_image(outputs, "90", os.path.join(folder, f"{base_prefix}_Color.png"))
    move_output_image(outputs, "95", os.path.join(folder, f"{base_prefix}_Alpha.png"))
    move_output_image(outputs, "91", os.path.join(folder, f"{base_prefix}_NormalGL.png"))
    move_output_image(outputs, "92", os.path.join(folder, f"{base_prefix}_Displacement.png"))
    move_output_image(outputs, "93", os.path.join(folder, f"{base_prefix}_Roughness.png"))
    move_output_image(outputs, "98", os.path.join(folder, f"{base_prefix}_Translucency.png"))
    if job["save_raw_cache"]:
        move_output_image(outputs, "96", job["raw_cache_path"])

    sp = job["species"]
    print(f"  [{sp['num']:02d} {sp['slug']}] {job['name_mid']} 2K RGBA DONE in {elapsed:.1f}s (seed={job['seed']})", flush=True)
    return {"elapsed_sec": elapsed, "seed": job["seed"], "path": folder, "raw_cache": job["raw_cache_path"]}


def generate_cutout_master(
    base: str,
    species: dict,
    part: str,
    prompt: str,
    res_size: int,
    seed: int,
    *,
    subfolder: str | None = None,
    save_raw_cache: bool = False,
    twig_atlas_prompt: bool = False,
    out_dir: str,
    steps: int = 20,
) -> dict:
    job = submit_cutout_master(
        base, species, part, prompt, res_size, seed,
        subfolder=subfolder, save_raw_cache=save_raw_cache,
        twig_atlas_prompt=twig_atlas_prompt, out_dir=out_dir, steps=steps,
    )
    return finalize_cutout_master(base, job)


def submit_seasonal_edit(
    base: str,
    species: dict,
    part: str,
    season: str,
    raw_input_name: str,
    alpha_input_name: str,
    summer_folder: str,
    out_dir: str,
    seed: int,
    steps: int = 20,
    keep_raw_for_iou: bool = False,
    disp_input_name: str | None = None,
) -> dict:
    tree_dir = os.path.join(out_dir, f"{species['num']:02d}_{species['slug']}")
    folder = os.path.join(tree_dir, part, season)
    base_prefix = f"{species['slug']}_{part}_{season}_2k"
    summer_prefix = f"{species['slug']}_{part}_summer_2k"

    if asset_complete(folder, base_prefix, is_bark=False):
        return {"skipped": True, "path": folder}

    is_damaged = (season == "damaged")
    wf_name = "flux2_dev_season_damaged_2k_native_api.json" if is_damaged else "flux2_dev_season_recolor_2k_native_api.json"
    g = load_wf(wf_name)

    noun = "single isolated tree leaf" if part == "leaf" else "isolated leafy tree branch cluster"
    if season == "spring":
        edit_prompt = (
            f"Edit ONLY the foliage colors cleanly while preserving the exact same {noun} silhouette, "
            "contour, position, orientation, petiole stem, vein pattern, and pure solid white (#FFFFFF) "
            f"background unchanged: change the mature summer green foliage into {species['spring']}. "
            "Keep the woody twig and stems in their exact original unchanged bark color and texture and preserve razor-sharp veins and pure flat white background. "
            "Keep every pixel of the leaf silhouette 100% flat, uncurled, and full-size with zero white gaps at the edges, "
            "zero shrinking, and cohesive natural color across the entire blade."
        )
    elif season == "autumn":
        edit_prompt = (
            f"Edit ONLY the foliage colors cleanly while preserving the exact same {noun} silhouette, "
            "contour, position, orientation, petiole stem, vein pattern, and pure solid white (#FFFFFF) "
            f"background unchanged: transform the summer foliage into {species['autumn']}. "
            "Keep the woody twig and stems in their exact original unchanged bark color and texture and preserve every vein line, serrated margin, and pure flat white background. "
            "Keep every pixel of the leaf silhouette 100% flat, uncurled, and full-size with zero white gaps at the edges, "
            "zero shrinking, and cohesive natural color across the entire blade."
        )
    else:
        edit_prompt = (
            f"Preserve the exact same {noun} layout, stem position, scale, overall silhouette, crisp veins, healthy original "
            f"summer foliage color, and pure solid white (#FFFFFF) studio background while adding ONLY light, subtle natural wear: "
            f"{species['damaged']}. "
            "Keep 85 to 95 percent of the foliage healthy, intact, flat, and in its natural summer color without heavy decay, "
            "shriveling, or large dead patches; restrict blemishes to a few small scattered brown spots, slight dry tip wear, "
            "and 1 to 2 small neat edge nibbles or tiny pinholes revealing pure solid white (#FFFFFF) background inside the tiny bitten spots."
        )

    g["300"]["inputs"]["image"] = raw_input_name
    g["305"]["inputs"]["image"] = alpha_input_name
    if not is_damaged and "307" in g and disp_input_name:
        g["307"]["inputs"]["image"] = disp_input_name
    g["3"]["inputs"]["text"] = edit_prompt
    g["15"]["inputs"]["noise_seed"] = seed
    g["17"]["inputs"]["steps"] = steps
    if "74" in g and "size" in g["74"].get("inputs", {}):
        g["74"]["inputs"]["size"] = 2048

    tag = f"tb_{species['num']:02d}_{part}_{season}"
    for nid, m in [("90", "Color"), ("95", "Alpha"), ("91", "NormalGL"), ("92", "Displacement"), ("93", "Roughness"), ("98", "Translucency"), ("96", "rawedit")]:
        if nid in g:
            g[nid]["inputs"]["filename_prefix"] = f"{tag}_{m}"

    pid, t0 = submit_graph(base, g, tag)
    return {
        "skipped": False,
        "pid": pid,
        "t0": t0,
        "tag": tag,
        "species": species,
        "part": part,
        "season": season,
        "seed": seed,
        "is_damaged": is_damaged,
        "folder": folder,
        "tree_dir": tree_dir,
        "base_prefix": base_prefix,
        "summer_folder": summer_folder,
        "summer_prefix": summer_prefix,
        "keep_raw_for_iou": keep_raw_for_iou,
    }


def finalize_seasonal_edit(base: str, job: dict) -> dict:
    if job.get("skipped"):
        return {"skipped": True, "path": job["path"]}
    outputs, elapsed = wait_graph(base, job["pid"], job["tag"], job["t0"])
    folder = job["folder"]
    base_prefix = job["base_prefix"]
    is_damaged = job["is_damaged"]
    move_output_image(outputs, "90", os.path.join(folder, f"{base_prefix}_Color.png"))
    move_output_image(outputs, "93", os.path.join(folder, f"{base_prefix}_Roughness.png"))
    move_output_image(outputs, "98", os.path.join(folder, f"{base_prefix}_Translucency.png"))

    if is_damaged:
        move_output_image(outputs, "95", os.path.join(folder, f"{base_prefix}_Alpha.png"))
        move_output_image(outputs, "91", os.path.join(folder, f"{base_prefix}_NormalGL.png"))
        move_output_image(outputs, "92", os.path.join(folder, f"{base_prefix}_Displacement.png"))
    else:
        for suf in ("Alpha", "NormalGL", "Displacement"):
            shutil.copy2(
                os.path.join(job["summer_folder"], f"{job['summer_prefix']}_{suf}.png"),
                os.path.join(folder, f"{base_prefix}_{suf}.png"),
            )

    raw_edit_cache = None
    if job["keep_raw_for_iou"]:
        cache_dir = os.path.join(job["tree_dir"], ".cache")
        raw_edit_cache = os.path.join(cache_dir, f"{job['part']}_{job['season']}_raw_1024.png")
        move_output_image(outputs, "96", raw_edit_cache)
    else:
        remove_output_node_file(outputs, "96")

    sp = job["species"]
    print(f"  [{sp['num']:02d} {sp['slug']}] {job['part']}/{job['season']} 2K RGBA DONE in {elapsed:.1f}s (seed={job['seed']})", flush=True)
    return {"elapsed_sec": elapsed, "seed": job["seed"], "path": folder, "raw_edit": raw_edit_cache}


def generate_seasonal_edit(
    base: str,
    species: dict,
    part: str,
    season: str,
    raw_input_name: str,
    alpha_input_name: str,
    summer_folder: str,
    out_dir: str,
    seed: int,
    steps: int = 20,
    keep_raw_for_iou: bool = False,
    disp_input_name: str | None = None,
) -> dict:
    job = submit_seasonal_edit(
        base, species, part, season,
        raw_input_name, alpha_input_name, summer_folder, out_dir,
        seed, steps=steps, keep_raw_for_iou=keep_raw_for_iou, disp_input_name=disp_input_name,
    )
    return finalize_seasonal_edit(base, job)


def compute_raw_alignment_iou(species: dict, out_dir: str) -> dict:
    """Measure raw BiRefNet silhouette IoU between summer_raw_1024 and spring/autumn/damaged_raw_1024."""
    sys.path.insert(0, os.path.join(COMFY_ROOT, "custom_nodes"))
    import torch
    from flux3_pbr_utils import BiRefNetMatting

    tree_dir = os.path.join(out_dir, f"{species['num']:02d}_{species['slug']}")
    cache_dir = os.path.join(tree_dir, ".cache")
    matcher = BiRefNetMatting()
    results = {}

    def load_bin(path: str) -> np.ndarray:
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0)
        _, _, mask = matcher.execute(t, model_dir="BiRefNet_HR-matting", infer_size=1024, fg_refine=False)
        return mask[0].numpy() > 0.5

    for part in ("leaf", "leaf_cluster"):
        s_path = os.path.join(cache_dir, f"{part}_summer_raw_1024.png")
        if not os.path.isfile(s_path):
            continue
        m_sum = load_bin(s_path)
        part_res = {"summer_fg_frac": round(float(m_sum.mean()), 4)}
        for season in ("spring", "autumn", "damaged"):
            e_path = os.path.join(cache_dir, f"{part}_{season}_raw_1024.png")
            if not os.path.isfile(e_path):
                continue
            m_ed = load_bin(e_path)
            inter = float(np.logical_and(m_sum, m_ed).sum())
            union = float(np.logical_or(m_sum, m_ed).sum())
            iou = inter / union if union > 0 else 0.0
            part_res[f"{season}_iou"] = round(iou, 4)
            part_res[f"{season}_fg_frac"] = round(float(m_ed.mean()), 4)
        results[part] = part_res
    return results


def checker_thumb(rgba_path: str, size: int = 384, tile: int = 24) -> Image.Image:
    im = Image.open(rgba_path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (((xx // tile) + (yy // tile)) % 2).astype(np.uint8)
    bg = np.where(c[..., None] == 0, np.uint8(52), np.uint8(86))
    bg = np.repeat(bg, 3, axis=2).astype(np.float32)
    arr = np.asarray(im, dtype=np.float32)
    a = arr[..., 3:4] / 255.0
    comp = arr[..., :3] * a + bg * (1.0 - a)
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


def rgb_thumb(img_path: str, size: int = 384) -> Image.Image:
    return Image.open(img_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def build_tree_contact_sheet(species: dict, out_dir: str) -> str:
    slug = species["slug"]
    tree_dir = os.path.join(out_dir, f"{species['num']:02d}_{slug}")
    cs_dir = os.path.join(out_dir, "contact_sheets")
    os.makedirs(cs_dir, exist_ok=True)
    out_path = os.path.join(cs_dir, f"{species['num']:02d}_{slug}_sheet.png")

    tw = 384
    hd = 24
    tiles: list[tuple[str, Image.Image | None]] = [
        ("Bark 01 (2K Native)", rgb_thumb(os.path.join(tree_dir, "bark_01", f"{slug}_bark_01_2k_Color.png"), tw)),
        ("Bark 02 (2K Native)", rgb_thumb(os.path.join(tree_dir, "bark_02", f"{slug}_bark_02_2k_Color.png"), tw)),
        ("Twig Atlas (2K RGBA)", checker_thumb(os.path.join(tree_dir, "twig_atlas", f"{slug}_twig_atlas_2k_Color.png"), tw)),
        (
            "Fruit / Flower (2K RGBA)" if species["fruit_flower"] else "Fruit / Flower (N/A)",
            checker_thumb(os.path.join(tree_dir, "fruit_flower", f"{slug}_fruit_flower_2k_Color.png"), tw)
            if species["fruit_flower"] else None,
        ),
        ("Leaf Spring", checker_thumb(os.path.join(tree_dir, "leaf", "spring", f"{slug}_leaf_spring_2k_Color.png"), tw)),
        ("Leaf Summer (Master)", checker_thumb(os.path.join(tree_dir, "leaf", "summer", f"{slug}_leaf_summer_2k_Color.png"), tw)),
        ("Leaf Autumn", checker_thumb(os.path.join(tree_dir, "leaf", "autumn", f"{slug}_leaf_autumn_2k_Color.png"), tw)),
        ("Leaf Damaged", checker_thumb(os.path.join(tree_dir, "leaf", "damaged", f"{slug}_leaf_damaged_2k_Color.png"), tw)),
        ("Cluster Spring", checker_thumb(os.path.join(tree_dir, "leaf_cluster", "spring", f"{slug}_leaf_cluster_spring_2k_Color.png"), tw)),
        ("Cluster Summer (Master)", checker_thumb(os.path.join(tree_dir, "leaf_cluster", "summer", f"{slug}_leaf_cluster_summer_2k_Color.png"), tw)),
        ("Cluster Autumn", checker_thumb(os.path.join(tree_dir, "leaf_cluster", "autumn", f"{slug}_leaf_cluster_autumn_2k_Color.png"), tw)),
        ("Cluster Damaged", checker_thumb(os.path.join(tree_dir, "leaf_cluster", "damaged", f"{slug}_leaf_cluster_damaged_2k_Color.png"), tw)),
        ("Leaf Spring Translucency", rgb_thumb(os.path.join(tree_dir, "leaf", "spring", f"{slug}_leaf_spring_2k_Translucency.png"), tw)),
        ("Leaf Summer Translucency", rgb_thumb(os.path.join(tree_dir, "leaf", "summer", f"{slug}_leaf_summer_2k_Translucency.png"), tw)),
        ("Leaf Autumn Translucency", rgb_thumb(os.path.join(tree_dir, "leaf", "autumn", f"{slug}_leaf_autumn_2k_Translucency.png"), tw)),
        ("Cluster Summer Translucency", rgb_thumb(os.path.join(tree_dir, "leaf_cluster", "summer", f"{slug}_leaf_cluster_summer_2k_Translucency.png"), tw)),
    ]

    sheet = Image.new("RGB", (tw * 4, (tw + hd) * 4), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, pim) in enumerate(tiles):
        r, c = idx // 4, idx % 4
        x0, y0 = c * tw, r * (tw + hd)
        draw.text((x0 + 8, y0 + 5), f"{species['num']:02d} {species['name']} | {label}" if idx == 0 else label, fill=(232, 238, 248))
        if pim is not None:
            sheet.paste(pim, (x0, y0 + hd))
        else:
            draw.rectangle([x0 + 16, y0 + hd + 16, x0 + tw - 16, y0 + hd + tw - 16], outline=(55, 62, 78), width=2)
            draw.text((x0 + 100, y0 + hd + 175), "No Fruit/Flower", fill=(130, 140, 160))
    sheet.save(out_path)
    return out_path


def build_overview_sheet(out_dir: str) -> str | None:
    present = [t for t in TREES if os.path.isdir(os.path.join(out_dir, f"{t['num']:02d}_{t['slug']}", "twig_atlas"))]
    if not present:
        return None
    tw = 192
    hd = 22
    cols = 5  # Bark 01, Leaf Summer, Leaf Autumn, Cluster Summer, Twig Atlas
    row_h = tw + hd
    sheet = Image.new("RGB", (tw * cols + 180, row_h * len(present)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for r, t in enumerate(present):
        slug = t["slug"]
        tdir = os.path.join(out_dir, f"{t['num']:02d}_{slug}")
        y0 = r * row_h
        draw.text((10, y0 + tw // 2), f"{t['num']:02d}. {t['name']}", fill=(235, 240, 250))
        items = [
            rgb_thumb(os.path.join(tdir, "bark_01", f"{slug}_bark_01_2k_Color.png"), tw),
            checker_thumb(os.path.join(tdir, "leaf", "summer", f"{slug}_leaf_summer_2k_Color.png"), tw, tile=16),
            checker_thumb(os.path.join(tdir, "leaf", "autumn", f"{slug}_leaf_autumn_2k_Color.png"), tw, tile=16),
            checker_thumb(os.path.join(tdir, "leaf_cluster", "summer", f"{slug}_leaf_cluster_summer_2k_Color.png"), tw, tile=16),
            checker_thumb(os.path.join(tdir, "twig_atlas", f"{slug}_twig_atlas_2k_Color.png"), tw, tile=16),
        ]
        for c, pim in enumerate(items):
            x0 = 180 + c * tw
            if r == 0:
                hdrs = ["Bark 01", "Leaf Summer", "Leaf Autumn", "Cluster Summer", "Twig Atlas"]
                draw.text((x0 + 6, 4), hdrs[c], fill=(160, 195, 255))
            sheet.paste(pim, (x0, y0 + hd))
    ov_path = os.path.join(out_dir, "all_25_trees_overview.png")
    sheet.save(ov_path)
    return ov_path


def parse_tree_selection(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(1, len(TREES) + 1))
    picked: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            picked.update(range(int(a), int(b) + 1))
        else:
            picked.add(int(part))
    return sorted(n for n in picked if 1 <= n <= len(TREES))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", default="all", help="Tree numbers to run (e.g. '1', '2-25', '1,3,5', or 'all')")
    ap.add_argument("--out-dir", default=os.path.join(COMFY_ROOT, "output", "blender_trees_2k_native"), help="Output dataset root directory")
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    ap.add_argument("--steps", type=int, default=20, help="FLUX.2 [dev] steps per asset")
    ap.add_argument("--check-iou", action="store_true", help="Keep raw seasonal edits briefly to measure BiRefNet alignment IoU")
    args = ap.parse_args()

    selected = parse_tree_selection(args.trees)
    if not selected:
        sys.exit("No valid trees selected.")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(INPUT_DIR, exist_ok=True)
    base = args.server.rstrip("/")
    ensure_server(base)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    else:
        manifest = {"generator": "FLUX.2 [dev] 32B FP8 Native 2K + Marigold V2 20B + AlbedoDetailPreserve + 1x-PBRify + BiRefNet_HR-matting (No 4x Upscaler)", "trees": {}}

    with ThreadPoolExecutor(max_workers=2) as cs_pool:
        cs_futures = []
        for tnum in selected:
            sp = TREES[tnum - 1]
            t_start = time.time()
            print(f"\n=== TREE {sp['num']:02d}/{len(TREES)}: {sp['name']} ({sp['slug']}) ===", flush=True)
            tree_dir = os.path.join(args.out_dir, f"{sp['num']:02d}_{sp['slug']}")
            os.makedirs(tree_dir, exist_ok=True)
            temp_inputs: list[str] = []
            tree_stats: dict = {"name": sp["name"], "slug": sp["slug"], "assets": {}}

            try:
                # 1 & 2: Seamless 4K Barks (2 distinct seeds & surface characters)
                tree_stats["assets"]["bark_01"] = generate_bark(base, sp, 1, args.out_dir, steps=args.steps)
                tree_stats["assets"]["bark_02"] = generate_bark(base, sp, 2, args.out_dir, steps=args.steps)

                # 3: Queue all independent 2K cutout masters back-to-back on ComfyUI
                leaf_sum_job = submit_cutout_master(
                    base, sp, "leaf",
                    f"single isolated {sp['leaf']}",
                    2048,
                    BASE_SEED + sp["num"] * 100 + 10,
                    subfolder="summer",
                    save_raw_cache=True,
                    out_dir=args.out_dir,
                    steps=args.steps,
                )
                clus_sum_job = submit_cutout_master(
                    base, sp, "leaf_cluster",
                    sp["cluster"],
                    2048,
                    BASE_SEED + sp["num"] * 100 + 20,
                    subfolder="summer",
                    save_raw_cache=True,
                    out_dir=args.out_dir,
                    steps=args.steps,
                )
                fruit_job = None
                if sp["fruit_flower"]:
                    fruit_job = submit_cutout_master(
                        base, sp, "fruit_flower",
                        sp["fruit_flower"],
                        2048,
                        BASE_SEED + sp["num"] * 100 + 30,
                        out_dir=args.out_dir,
                        steps=args.steps,
                    )
                twig_job = submit_cutout_master(
                    base, sp, "twig_atlas",
                    sp["twig_atlas"],
                    2048,
                    BASE_SEED + sp["num"] * 100 + 40,
                    twig_atlas_prompt=True,
                    out_dir=args.out_dir,
                    steps=args.steps,
                )

                # 4: Finalize leaf/summer -> stage inputs -> immediately queue leaf/{spring,autumn,damaged}
                leaf_sum_res = finalize_cutout_master(base, leaf_sum_job)
                tree_stats["assets"]["leaf_summer"] = leaf_sum_res

                raw_in_leaf = f"treebatch_{sp['num']:02d}_leaf_raw.png"
                alpha_in_leaf = f"treebatch_{sp['num']:02d}_leaf_alpha.png"
                disp8_in_leaf = f"treebatch_{sp['num']:02d}_leaf_disp8.png"
                shutil.copy2(leaf_sum_res["raw_cache"], os.path.join(INPUT_DIR, raw_in_leaf))
                shutil.copy2(os.path.join(leaf_sum_res["path"], f"{sp['slug']}_leaf_summer_2k_Alpha.png"), os.path.join(INPUT_DIR, alpha_in_leaf))
                _write_disp8_input(os.path.join(leaf_sum_res["path"], f"{sp['slug']}_leaf_summer_2k_Displacement.png"), os.path.join(INPUT_DIR, disp8_in_leaf))
                temp_inputs.extend([os.path.join(INPUT_DIR, raw_in_leaf), os.path.join(INPUT_DIR, alpha_in_leaf), os.path.join(INPUT_DIR, disp8_in_leaf)])

                leaf_edit_jobs = []
                for s_idx, season in enumerate(("spring", "autumn", "damaged"), start=11):
                    leaf_edit_jobs.append((
                        season,
                        submit_seasonal_edit(
                            base, sp, "leaf", season,
                            raw_in_leaf, alpha_in_leaf, leaf_sum_res["path"], args.out_dir,
                            BASE_SEED + sp["num"] * 100 + s_idx, steps=args.steps, keep_raw_for_iou=args.check_iou,
                            disp_input_name=disp8_in_leaf,
                        ),
                    ))

                # 5: Finalize leaf_cluster/summer -> stage inputs -> immediately queue leaf_cluster/{spring,autumn,damaged}
                clus_sum_res = finalize_cutout_master(base, clus_sum_job)
                tree_stats["assets"]["leaf_cluster_summer"] = clus_sum_res

                raw_in_clus = f"treebatch_{sp['num']:02d}_cluster_raw.png"
                alpha_in_clus = f"treebatch_{sp['num']:02d}_cluster_alpha.png"
                disp8_in_clus = f"treebatch_{sp['num']:02d}_cluster_disp8.png"
                shutil.copy2(clus_sum_res["raw_cache"], os.path.join(INPUT_DIR, raw_in_clus))
                shutil.copy2(os.path.join(clus_sum_res["path"], f"{sp['slug']}_leaf_cluster_summer_2k_Alpha.png"), os.path.join(INPUT_DIR, alpha_in_clus))
                _write_disp8_input(os.path.join(clus_sum_res["path"], f"{sp['slug']}_leaf_cluster_summer_2k_Displacement.png"), os.path.join(INPUT_DIR, disp8_in_clus))
                temp_inputs.extend([os.path.join(INPUT_DIR, raw_in_clus), os.path.join(INPUT_DIR, alpha_in_clus), os.path.join(INPUT_DIR, disp8_in_clus)])

                clus_edit_jobs = []
                for s_idx, season in enumerate(("spring", "autumn", "damaged"), start=21):
                    clus_edit_jobs.append((
                        season,
                        submit_seasonal_edit(
                            base, sp, "leaf_cluster", season,
                            raw_in_clus, alpha_in_clus, clus_sum_res["path"], args.out_dir,
                            BASE_SEED + sp["num"] * 100 + s_idx, steps=args.steps, keep_raw_for_iou=args.check_iou,
                            disp_input_name=disp8_in_clus,
                        ),
                    ))

                # 6: Finalize remaining masters & all queued seasonal edits in submission order
                if fruit_job is not None:
                    tree_stats["assets"]["fruit_flower"] = finalize_cutout_master(base, fruit_job)
                tree_stats["assets"]["twig_atlas"] = finalize_cutout_master(base, twig_job)

                for season, job in leaf_edit_jobs:
                    tree_stats["assets"][f"leaf_{season}"] = finalize_seasonal_edit(base, job)
                for season, job in clus_edit_jobs:
                    tree_stats["assets"][f"leaf_cluster_{season}"] = finalize_seasonal_edit(base, job)

                if args.check_iou:
                    tree_stats["raw_alignment_iou"] = compute_raw_alignment_iou(sp, args.out_dir)
                    print(f"  [{sp['num']:02d} {sp['slug']}] Raw Seasonal IoU: {json.dumps(tree_stats['raw_alignment_iou'])}", flush=True)

                expected_cs_path = os.path.join(args.out_dir, "contact_sheets", f"{sp['num']:02d}_{sp['slug']}_sheet.png")
                cs_futures.append(cs_pool.submit(build_tree_contact_sheet, sp, args.out_dir))
                tree_stats["contact_sheet"] = expected_cs_path
                tree_stats["tree_elapsed_sec"] = round(time.time() - t_start, 2)
                manifest["trees"][f"{sp['num']:02d}_{sp['slug']}"] = tree_stats
                with open(manifest_path, "w", encoding="utf-8") as mf:
                    json.dump(manifest, mf, indent=2)
                print(f"=== TREE {sp['num']:02d} COMPLETE in {tree_stats['tree_elapsed_sec']}s ===", flush=True)
            finally:
                for p in temp_inputs:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass

        for fut in cs_futures:
            fut.result()

    ov_path = build_overview_sheet(args.out_dir)
    if ov_path:
        print(f"Overview contact sheet updated: {ov_path}", flush=True)


if __name__ == "__main__":
    main()
