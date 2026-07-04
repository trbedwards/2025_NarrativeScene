"""
Scene_5_web_player.py
=====================
Final pipeline stage: compile the Narrative-to-Scene outputs for one story
into a single self-contained, mobile-friendly HTML file that can be *played*
in any browser (desktop or phone) with no server, no dependencies.

Reads (from StoryFiles/):
    <id>_adventure_scene_output_FIXED.json            story text + time frames
    <id>_scene_summaries.json                         per-scene object lists + relations
    <id>_scene_generation_decisions.json              base/patch terrain decisions
    <id>_tile_matrix_with_objects.json                CA terrain (base/patch/combined)
    <id>_scene_object_affordance_layers.json          initial placement (for naming)
    <id>_scene_object_affordance_layers_RELOCATED.json  final placement
    <id>_matched_objects.json                         GameTileNet asset matches

Writes:
    WebPlayer/story_<id>_web_player.html              playable game (vanilla JS canvas)

Usage:
    python Scene_5_web_player.py                # story 0
    python Scene_5_web_player.py --story-id 0
    python Scene_5_web_player.py --artifact-out fragment.html   # body-only fragment
"""

import argparse
import difflib
import json
import os
import re

# --- ALIAS MAPPING (same as Scene_3_object_relocate_v2.py) ---
ALIAS_DICT = {
    "hollow oak": "hollow_oak",
    "ancient map": "ancient_map",
    "guardian dragon": "guardian_dragon",
    "crystal throne": "crystal_throne",
    "crystal cavern entrance": "crystal_cavern_entrance",
    "dense bushes": "dense_bushes",
    "wild creatures": "wild_creatures",
    "crystal cavern": "crystal_cavern",
    "rocky path": "rocky_path",
    "forest canopy": "forest_canopy",
    "shimmering light": "shimmering_light",
    "treacherous_paths": "treacherous_paths",
}

LAYER_KEYS = {
    "matrix_character": "characters",
    "matrix_item": "items",
    "matrix_interactive": "interactive_objects",
    "matrix_environment": "environment_objects",
}

TYPE_OF_LAYER = {
    "matrix_character": "character",
    "matrix_item": "item",
    "matrix_interactive": "interactive",
    "matrix_environment": "environment",
}


def normalize_name(name, available, cutoff=0.6):
    if name.lower() in ALIAS_DICT:
        return ALIAS_DICT[name.lower()]
    matches = difflib.get_close_matches(
        name.lower().replace(" ", "_"), available, n=1, cutoff=cutoff
    )
    return matches[0] if matches else None


def apply_relation(pos, relation):
    """Same displacement rules as Scene_3_object_relocate_v2.py."""
    x, y = pos
    return {
        "at the left of": (x, y - 3),
        "at the right of": (x, y + 3),
        "above": (x - 3, y),
        "below": (x + 3, y),
        "on top of": (x - 1, y),
    }.get(relation, (x, y))


def positions_of(matrix):
    """Cells == 1 in row-major order (mirrors numpy.where ordering)."""
    return [
        (r, c)
        for r, row in enumerate(matrix)
        for c, v in enumerate(row)
        if v == 1
    ]


def named_positions(scene, initial_layers):
    """
    Reproduce the identity tracking of Scene_3_object_relocate_v2.py:
    zip initial placements with the summary's name lists, then replay the
    spatial-relation relocation so every final cell carries its object name.
    """
    all_names = []
    for obj_type in LAYER_KEYS.values():
        all_names.extend(n.lower().replace(" ", "_") for n in scene.get(obj_type, []))

    name_info = {}  # normalized name -> dict(layer, pos, display, type)
    for key, obj_type in LAYER_KEYS.items():
        names = scene.get(obj_type, [])
        for pos, display in zip(positions_of(initial_layers[key]), names):
            norm = display.lower().replace(" ", "_")
            name_info[norm] = {
                "layer": key,
                "pos": pos,
                "display": display,
                "type": TYPE_OF_LAYER[key],
            }

    h = len(initial_layers["matrix_base"])
    w = len(initial_layers["matrix_base"][0])

    for rel in scene.get("spatial_relations", []):
        source = normalize_name(rel["source"], all_names)
        target = normalize_name(rel["target"], all_names)
        if not source or not target:
            continue
        tgt = name_info.get(target)
        src = name_info.get(source)
        if not tgt:
            continue
        x_new, y_new = apply_relation(tgt["pos"], rel["relation"])
        if 0 <= x_new < h and 0 <= y_new < w and src:
            src["pos"] = (x_new, y_new)

    return list(name_info.values())


def fallback_named_positions(scene, layers):
    """Row-major zip directly on the final matrices (no initial layer file)."""
    out = []
    for key, obj_type in LAYER_KEYS.items():
        names = scene.get(obj_type, [])
        for pos, display in zip(positions_of(layers[key]), names):
            out.append(
                {"pos": pos, "display": display, "type": TYPE_OF_LAYER[key], "layer": key}
            )
    return out


def ensure_playable(grid, hero_pos, objects):
    """
    Playability pass: the CA terrain plus relation-driven relocation can leave
    an object on a void cell or in a pocket the hero cannot reach. BFS the
    walkable region from the hero start and snap unreachable objects to the
    nearest reachable cell so every scene can always be completed.
    """
    from collections import deque

    h, w = len(grid), len(grid[0])

    def walkable(r, c):
        return 0 <= r < h and 0 <= c < w and grid[r][c] > 0

    hr, hc = hero_pos
    if not walkable(hr, hc):
        best = min(
            ((r, c) for r in range(h) for c in range(w) if grid[r][c] > 0),
            key=lambda p: abs(p[0] - hr) + abs(p[1] - hc),
        )
        hr, hc = best

    reach = {(hr, hc)}
    queue = deque([(hr, hc)])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if walkable(nr, nc) and (nr, nc) not in reach:
                reach.add((nr, nc))
                queue.append((nr, nc))

    occupied = set()
    for obj in objects:
        r, c = obj["pos"]
        neighbors = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        ok = (r, c) in reach or any(n in reach for n in neighbors)
        if not ok or (r, c) == (hr, hc) or (r, c) in occupied:
            r, c = min(
                (p for p in reach if p != (hr, hc) and p not in occupied),
                key=lambda p: abs(p[0] - r) + abs(p[1] - c),
            )
            obj["pos"] = (r, c)
        occupied.add(tuple(obj["pos"]))

    return (hr, hc)


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def assign_sentences(sentences, scenes):
    """
    Align story sentences to scenes by keyword overlap (order preserving):
    each sentence goes to the best-matching scene at or after the previous one.
    """
    keywords = []
    for scene in scenes:
        words = set(re.findall(r"[a-z]+", scene["scene_title"].lower()))
        for obj_type in LAYER_KEYS.values():
            for name in scene.get(obj_type, []):
                words |= set(re.findall(r"[a-z]+", name.lower()))
        keywords.append(words)

    buckets = [[] for _ in scenes]
    current = 0
    for sent in sentences:
        sent_words = set(re.findall(r"[a-z]+", sent.lower()))
        scores = [
            len(sent_words & kw) if i >= current else -1
            for i, kw in enumerate(keywords)
        ]
        best = max(range(len(scenes)), key=lambda i: scores[i])
        if scores[best] <= 0:
            best = current
        buckets[best].append(sent)
        current = best
    return buckets


def build_game_data(story_id, story_dir):
    def load(suffix, required=True):
        path = os.path.join(story_dir, f"{story_id}_{suffix}")
        if not os.path.exists(path):
            if required:
                raise FileNotFoundError(path)
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    story = load("adventure_scene_output_FIXED.json")
    summaries = load("scene_summaries.json")
    relocated = load("scene_object_affordance_layers_RELOCATED.json")
    initial = load("scene_object_affordance_layers.json", required=False)
    tile_matrix = load("tile_matrix_with_objects.json", required=False)
    matched = load("matched_objects.json", required=False) or {}
    decisions = load("scene_generation_decisions.json", required=False) or []

    original_predicates = {}
    for frame in story.get("time_frames", []):
        lines = []
        for rel in frame.get("scene_relations", []):
            lines.append(re.sub(r"\[(.+?)\]", r"\1", rel))
        original_predicates[frame.get("title", "")] = lines

    sentences = split_sentences(story.get("original_story", ""))
    sentence_buckets = assign_sentences(sentences, summaries)

    scenes = []
    for i, scene in enumerate(summaries):
        title = scene["scene_title"]
        layers = relocated[title]

        if tile_matrix and title in tile_matrix.get("scene_maps", {}):
            grid = tile_matrix["scene_maps"][title]["combined"]
        else:
            grid = layers["matrix_base"]

        if initial and title in initial:
            objects = named_positions(scene, initial[title])
        else:
            objects = fallback_named_positions(scene, layers)

        decision = next(
            (d for d in decisions if d.get("scene_title") == title), {}
        )

        hero_name = summaries[0]["characters"][0] if summaries[0].get("characters") else None
        hero_obj = next(
            (o for o in objects if o["type"] == "character" and o["display"] == hero_name),
            None,
        )
        hero_pos = hero_obj["pos"] if hero_obj else (0, 0)
        others = [o for o in objects if o is not hero_obj]
        hero_pos = ensure_playable(grid, hero_pos, others)
        if hero_obj:
            hero_obj["pos"] = hero_pos

        scenes.append(
            {
                "title": title,
                "base": scene.get("base", "plain"),
                "patch": scene.get("patch", []),
                "grid": grid,
                "objects": [
                    {
                        "name": o["display"],
                        "type": o["type"],
                        "row": o["pos"][0],
                        "col": o["pos"][1],
                        "asset": (matched.get(o["display"]) or [None])[0],
                    }
                    for o in objects
                ],
                "relations": scene.get("spatial_relations", []),
                "narration": original_predicates.get(title, []),
                "sentences": sentence_buckets[i],
                "decision": {
                    "suggested_terrains": decision.get("suggested_terrains", []),
                    "chosen_base": decision.get("chosen_base", scene.get("base")),
                },
            }
        )

    hero = summaries[0]["characters"][0] if summaries and summaries[0].get("characters") else "Hero"

    return {
        "story_id": story_id,
        "hero": hero,
        "title": f"Story {story_id}: {summaries[0]['scene_title'] if summaries else 'Adventure'}",
        "original_story": story.get("original_story", ""),
        "scenes": scenes,
    }


HTML_TEMPLATE = r"""__DOC_OPEN__
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<style>
  :root {
    --bg: #101418; --panel: #1b222b; --panel2: #232d38; --ink: #e8eef4;
    --dim: #9fb0c0; --gold: #f0c060; --accent: #62b6cb;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    background: var(--bg); color: var(--ink);
    font-family: Georgia, 'Times New Roman', serif;
    display: flex; flex-direction: column; align-items: center;
    touch-action: manipulation; -webkit-user-select: none; user-select: none;
    overscroll-behavior: none;
  }
  #app { width: 100%; max-width: 720px; padding: 8px; display: flex; flex-direction: column; gap: 8px; }
  header { text-align: center; padding: 4px 0 0; }
  header h1 { font-size: 1.05rem; color: var(--gold); font-weight: 600; letter-spacing: .04em; }
  header .sub { font-size: .72rem; color: var(--dim); font-family: system-ui, sans-serif; }
  #hud {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-family: system-ui, sans-serif; font-size: .78rem; color: var(--dim);
    background: var(--panel); border-radius: 8px; padding: 6px 10px;
  }
  #hud .goal b { color: var(--gold); }
  #bag { font-size: .95rem; }
  #stage { position: relative; width: 100%; }
  canvas { display: block; width: 100%; border-radius: 10px; background: #0a0d10; }
  #msg {
    min-height: 3.2em; background: var(--panel); border-radius: 8px; padding: 8px 12px;
    font-size: .88rem; line-height: 1.45; color: var(--ink);
  }
  #msg .cap { display: block; font-family: system-ui, sans-serif; font-size: .68rem; color: var(--dim); margin-top: 4px; }
  #controls { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  #dpad { display: grid; grid-template-columns: repeat(3, 54px); grid-template-rows: repeat(3, 54px); gap: 4px; }
  #dpad button {
    background: var(--panel2); color: var(--ink); border: 1px solid #35414f; border-radius: 10px;
    font-size: 1.3rem; cursor: pointer; -webkit-tap-highlight-color: transparent;
  }
  #dpad button:active { background: #31404f; }
  #dpad .blank { visibility: hidden; }
  #sidebtns { display: flex; flex-direction: column; gap: 8px; flex: 1; }
  .btn {
    background: var(--panel2); color: var(--ink); border: 1px solid #35414f; border-radius: 10px;
    padding: 12px 10px; font-size: .9rem; font-family: system-ui, sans-serif; cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  .btn.primary { background: #7a5c1e; border-color: var(--gold); color: #ffe9b0; }
  .btn.primary:disabled { opacity: .35; }
  .btn.pulse { animation: pulse 1.2s infinite; }
  @keyframes pulse { 50% { box-shadow: 0 0 14px 2px rgba(240,192,96,.55); } }
  #overlay {
    position: fixed; inset: 0; background: rgba(8,10,14,.94);
    overflow-y: auto; z-index: 50;
  }
  #overlay .ovin {
    min-height: 100%; display: flex; flex-direction: column; justify-content: center;
    align-items: center; text-align: center; padding: 28px 20px; gap: 14px;
    max-width: 720px; margin: 0 auto;
  }
  #overlay.hidden { display: none; }
  #overlay h2 { color: var(--gold); font-size: 1.15rem; }
  #overlay p { font-size: .92rem; line-height: 1.55; max-width: 46ch; color: var(--ink); }
  #overlay .meta { font-family: system-ui, sans-serif; font-size: .72rem; color: var(--dim); }
  footer { font-family: system-ui, sans-serif; font-size: .66rem; color: #5c6b7a; text-align: center; padding-bottom: 10px; }
</style>
<div id="app">
  <header>
    <h1 id="gtitle"></h1>
    <div class="sub">Narrative-to-Scene pipeline &middot; playable build</div>
  </header>
  <div id="hud">
    <span id="scenelabel"></span>
    <span class="goal" id="goal"></span>
    <span id="bag" title="inventory"></span>
  </div>
  <div id="stage">
    <canvas id="cv"></canvas>
    <div id="overlay" class="hidden"></div>
  </div>
  <div id="msg"></div>
  <div id="controls">
    <div id="dpad">
      <button class="blank"></button><button data-d="up">&#9650;</button><button class="blank"></button>
      <button data-d="left">&#9664;</button><button class="blank"></button><button data-d="right">&#9654;</button>
      <button class="blank"></button><button data-d="down">&#9660;</button><button class="blank"></button>
    </div>
    <div id="sidebtns">
      <button class="btn primary" id="nextbtn" disabled>Continue &#10142;</button>
      <button class="btn" id="storybtn">&#128214; Story</button>
    </div>
  </div>
  <footer>Generated by Scene_5_web_player.py &middot; EXAG 2025 Narrative-to-Scene &middot; move: arrows / WASD / swipe / D-pad</footer>
</div>
<script>
const DATA = __GAME_DATA__;

const EMOJI_RULES = [
  [/dragon/i, "\u{1F409}"], [/wolf|creature|beast/i, "\u{1F43A}"],
  [/elara|hero|girl|princess/i, "\u{1F9DD}"], [/knight|warrior/i, "\u{1F9B8}"],
  [/map/i, "\u{1F5FA}️"], [/key/i, "\u{1F511}"], [/gem|crystal ball/i, "\u{1F52E}"],
  [/oak|tree/i, "\u{1F333}"], [/bush/i, "\u{1F33F}"], [/throne|chair/i, "\u{1FA91}"],
  [/entrance|door|gate/i, "\u{1F6AA}"], [/cavern|cave/i, "\u{1F573}️"],
  [/light|sun/i, "✨"], [/chest|treasure/i, "\u{1F4B0}"], [/scroll|book/i, "\u{1F4DC}"],
  [/sword/i, "⚔️"], [/potion/i, "\u{1F9EA}"], [/flower/i, "\u{1F338}"],
  [/rock|boulder|stone/i, "\u{1FAA8}"], [/water|lake|river/i, "\u{1F30A}"]
];
const TYPE_EMOJI = { character: "\u{1F9CD}", item: "✨", interactive: "\u{1F52E}", environment: "\u{1F332}" };
function emojiFor(o) {
  for (const [re, e] of EMOJI_RULES) if (re.test(o.name)) return e;
  return TYPE_EMOJI[o.type] || "❓";
}

const TERRAIN = {
  forest:   { walk: ["#3f6d33", "#457938", "#38612d"], void: "#141f16", patch: "#79a86a" },
  mountain: { walk: ["#8a7355", "#947d5e", "#7f694c"], void: "#2a2d33", patch: "#c8b28a" },
  rocky:    { walk: ["#6f7278", "#787b82", "#65686e"], void: "#1e2126", patch: "#9ba0a8" },
  cave:     { walk: ["#5a5560", "#635d6a", "#514c57"], void: "#17151b", patch: "#8f86a0" },
  desert:   { walk: ["#c9a86b", "#d2b177", "#bf9d60"], void: "#4a3d28", patch: "#e8d3a0" },
  plain:    { walk: ["#6f8f4f", "#789a57", "#658246"], void: "#20261a", patch: "#a4c084" }
};
function terrainOf(base) {
  for (const k of Object.keys(TERRAIN)) if (base.toLowerCase().includes(k)) return TERRAIN[k];
  return TERRAIN.plain;
}
function patchColor(patchNames, t) {
  const s = (patchNames || []).join(" ").toLowerCase();
  if (/crystal|ice|frozen/.test(s)) return "#7fc4d8";
  if (/path|road|trail/.test(s)) return "#c2a374";
  if (/lava|fire/.test(s)) return "#c96b45";
  return t.patch;
}

const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const overlay = document.getElementById("overlay");
const msg = document.getElementById("msg");
const nextbtn = document.getElementById("nextbtn");
const goalEl = document.getElementById("goal");
const bagEl = document.getElementById("bag");
const sceneLabel = document.getElementById("scenelabel");
document.getElementById("gtitle").textContent = DATA.hero + "'s Journey";

let S = null;               // current scene state
let sceneIdx = -1;
let inventory = [];
let mode = "intro";         // intro | play | end

function sceneState(i) {
  const sc = DATA.scenes[i];
  const grid = sc.grid;
  const objs = sc.objects.map(o => ({ ...o, done: false, gone: false }));
  const heroIdx = objs.findIndex(o => o.type === "character" && o.name === DATA.hero);
  let hero;
  if (heroIdx >= 0) { hero = objs[heroIdx]; hero.gone = true; hero.done = true; }
  const start = hero ? [hero.row, hero.col] : findWalkable(grid);
  return { sc, grid, objs, pr: start[0], pc: start[1], h: grid.length, w: grid[0].length };
}
function findWalkable(grid) {
  for (let r = 0; r < grid.length; r++)
    for (let c = 0; c < grid[0].length; c++)
      if (grid[r][c] > 0) return [r, c];
  return [0, 0];
}
function todo() { return S.objs.filter(o => !o.done); }

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const cssW = cv.clientWidth;
  const tile = Math.max(20, Math.floor(cssW / 18));
  const cssH = Math.min(Math.round(cssW * 0.72), S ? S.h * tile : 400);
  cv.style.height = cssH + "px";
  cv.width = Math.round(cssW * dpr);
  cv.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener("resize", resize);

function draw() {
  if (!S) return;
  const cssW = cv.clientWidth, cssH = parseFloat(cv.style.height) || cv.clientHeight;
  const tile = Math.max(20, Math.floor(cssW / 18));
  const t = terrainOf(S.sc.base);
  const pc = patchColor(S.sc.patch, t);
  let camR = S.pr - cssH / tile / 2, camC = S.pc - cssW / tile / 2;
  camR = Math.max(0, Math.min(camR, S.h - cssH / tile));
  camC = Math.max(0, Math.min(camC, S.w - cssW / tile));
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = t.void; ctx.fillRect(0, 0, cssW, cssH);
  const r0 = Math.floor(camR), c0 = Math.floor(camC);
  const rows = Math.ceil(cssH / tile) + 1, cols = Math.ceil(cssW / tile) + 1;
  for (let r = r0; r < Math.min(S.h, r0 + rows); r++) {
    for (let c = c0; c < Math.min(S.w, c0 + cols); c++) {
      const v = S.grid[r][c];
      const x = (c - camC) * tile, y = (r - camR) * tile;
      if (v === 0) {
        ctx.fillStyle = t.void;
        ctx.fillRect(x, y, tile + 1, tile + 1);
        if ((r * 31 + c * 17) % 7 === 0) {
          ctx.fillStyle = "rgba(255,255,255,0.03)";
          ctx.fillRect(x + tile * .3, y + tile * .3, tile * .16, tile * .16);
        }
      } else {
        ctx.fillStyle = v >= 2 ? pc : t.walk[(r * 7 + c * 13) % 3];
        ctx.fillRect(x, y, tile + 1, tile + 1);
        ctx.fillStyle = "rgba(0,0,0,0.07)";
        if ((r + c) % 2 === 0) ctx.fillRect(x, y, tile + 1, tile + 1);
      }
    }
  }
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.font = Math.floor(tile * 0.78) + "px serif";
  for (const o of S.objs) {
    if (o.gone) continue;
    const x = (o.col - camC) * tile + tile / 2, y = (o.row - camR) * tile + tile / 2;
    if (o.done) ctx.globalAlpha = 0.55;
    ctx.fillText(emojiFor(o), x, y);
    ctx.globalAlpha = 1;
    if (!o.done) {
      ctx.fillStyle = "rgba(240,192,96,0.9)";
      ctx.beginPath(); ctx.arc(x + tile * .32, y - tile * .32, tile * .09, 0, 7); ctx.fill();
    }
  }
  const hx = (S.pc - camC) * tile + tile / 2, hy = (S.pr - camR) * tile + tile / 2;
  ctx.beginPath(); ctx.arc(hx, hy + tile * .18, tile * .34, 0, 7);
  ctx.fillStyle = "rgba(0,0,0,0.28)"; ctx.fill();
  ctx.fillText(emojiFor({ name: DATA.hero, type: "character" }), hx, hy);
}

function setMsg(html) { msg.innerHTML = html; }
function refreshHud() {
  sceneLabel.textContent = sceneIdx < 0
    ? DATA.scenes.length + " scenes"
    : "Scene " + (sceneIdx + 1) + " / " + DATA.scenes.length;
  const left = todo().length;
  goalEl.innerHTML = left > 0 ? "Explore: <b>" + left + "</b> left" : "✓ scene complete";
  bagEl.textContent = inventory.length ? "\u{1F392} " + inventory.join(" ") : "\u{1F392} –";
  const ready = left === 0;
  nextbtn.disabled = !ready;
  nextbtn.classList.toggle("pulse", ready);
  nextbtn.innerHTML = sceneIdx >= DATA.scenes.length - 1 ? "Finish ✨" : "Continue ➞";
}

function interact(o) {
  o.done = true;
  const rels = [];
  const rx = new RegExp(o.name.replace(/[_\s]+/g, "[_ ]"), "i");
  for (const line of S.sc.narration) if (rx.test(line)) rels.push(line);
  for (const r of S.sc.relations) {
    const line = r.source.replace(/_/g, " ") + " is " + r.relation + " " + r.target.replace(/_/g, " ");
    if (rx.test(line) && !rels.some(x => x.toLowerCase() === line.toLowerCase())) rels.push(line);
  }
  let head;
  if (o.type === "item") {
    o.gone = true;
    inventory.push(emojiFor(o));
    head = "You picked up the <b>" + o.name + "</b>! " + emojiFor(o);
  } else if (o.type === "character") {
    head = "You meet <b>" + o.name.replace(/_/g, " ") + "</b> " + emojiFor(o);
  } else {
    head = "You examine the <b>" + o.name.replace(/_/g, " ") + "</b> " + emojiFor(o);
  }
  let body = rels.length ? "<br><i>" + rels.join(". ") + ".</i>" : "";
  let cap = o.asset ? '<span class="cap">GameTileNet match: ' + o.asset + "</span>" : "";
  setMsg(head + body + cap);
  refreshHud(); draw();
}

function move(dr, dc) {
  if (mode !== "play") return;
  const nr = S.pr + dr, nc = S.pc + dc;
  if (nr < 0 || nc < 0 || nr >= S.h || nc >= S.w) return;
  const hit = S.objs.find(o => !o.gone && o.row === nr && o.col === nc);
  if (hit) { interact(hit); return; }
  if (S.grid[nr][nc] === 0) {
    setMsg("<i>The " + S.sc.base + " is impassable there.</i>");
    return;
  }
  S.pr = nr; S.pc = nc;
  draw();
}

function showOverlay(html) {
  overlay.innerHTML = "<div class='ovin'>" + html + "</div>";
  overlay.classList.remove("hidden");
  overlay.scrollTop = 0;
}
function hideOverlay() { overlay.classList.add("hidden"); }

function startScene(i) {
  sceneIdx = i;
  S = sceneState(i);
  mode = "card";
  const sc = S.sc;
  const para = sc.sentences.join(" ") || DATA.original_story;
  showOverlay(
    "<div class='meta'>Scene " + (i + 1) + " of " + DATA.scenes.length + " · terrain: " +
    sc.base + (sc.patch.length ? " + " + sc.patch.map(p => p.replace(/_/g, " ")).join(", ") : "") + "</div>" +
    "<h2>" + sc.title + "</h2><p>" + para + "</p>" +
    "<button class='btn primary' id='go'>Enter scene ▶</button>"
  );
  document.getElementById("go").onclick = () => {
    hideOverlay(); mode = "play";
    setMsg("Walk into the glowing objects to interact with them.");
    refreshHud(); resize();
  };
  refreshHud(); resize();
}

function finish() {
  mode = "end";
  const last = DATA.scenes[DATA.scenes.length - 1];
  const tail = last.sentences.length ? last.sentences[last.sentences.length - 1] : "";
  showOverlay(
    "<h2>✨ The End ✨</h2><p>" + tail + "</p>" +
    "<div class='meta'>You explored " + DATA.scenes.length + " scenes and collected " +
    inventory.length + " item(s) " + inventory.join(" ") + "</div>" +
    "<button class='btn primary' id='again'>Play again ↻</button>"
  );
  document.getElementById("again").onclick = () => { inventory = []; startScene(0); };
}

nextbtn.onclick = () => {
  if (nextbtn.disabled) return;
  if (sceneIdx >= DATA.scenes.length - 1) finish();
  else startScene(sceneIdx + 1);
};
document.getElementById("storybtn").onclick = () => {
  if (mode !== "play") return;
  mode = "paused";
  showOverlay("<h2>The Story</h2><p>" + DATA.original_story + "</p><button class='btn primary' id='back'>Back ▶</button>");
  document.getElementById("back").onclick = () => { hideOverlay(); mode = "play"; };
};

const DIRS = { up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1] };
document.querySelectorAll("#dpad button[data-d]").forEach(b => {
  b.addEventListener("click", () => move(...DIRS[b.dataset.d]));
});
window.addEventListener("keydown", e => {
  const k = { ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
              w: "up", s: "down", a: "left", d: "right" }[e.key];
  if (k) { e.preventDefault(); move(...DIRS[k]); }
});
let touchStart = null;
cv.addEventListener("touchstart", e => {
  touchStart = [e.touches[0].clientX, e.touches[0].clientY];
}, { passive: true });
cv.addEventListener("touchend", e => {
  if (!touchStart) return;
  const dx = e.changedTouches[0].clientX - touchStart[0];
  const dy = e.changedTouches[0].clientY - touchStart[1];
  touchStart = null;
  if (Math.abs(dx) < 18 && Math.abs(dy) < 18) return;
  if (Math.abs(dx) > Math.abs(dy)) move(0, dx > 0 ? 1 : -1);
  else move(dy > 0 ? 1 : -1, 0);
}, { passive: true });

// --- intro ---
S = sceneState(0);
const introSentences = DATA.original_story.match(/[^.!?]+[.!?]+/g) || [DATA.original_story];
const intro = introSentences.slice(0, 2).join(" ").trim() + (introSentences.length > 2 ? " …" : "");
showOverlay(
  "<h2>" + DATA.hero + "'s Journey</h2>" +
  "<p>" + intro + "</p>" +
  "<div class='meta'>An adventure generated by the Narrative-to-Scene pipeline (EXAG 2025)</div>" +
  "<button class='btn primary' id='begin'>Begin ▶</button>"
);
document.getElementById("begin").onclick = () => startScene(0);
refreshHud(); resize();
</script>
__DOC_CLOSE__"""


def render_html(game_data, full_document=True):
    title = game_data["hero"] + "'s Journey — Narrative-to-Scene Player"
    doc_open = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">'
        if full_document
        else ""
    )
    doc_close = "</html>" if full_document else ""
    html = (
        HTML_TEMPLATE.replace("__TITLE__", title)
        .replace("__GAME_DATA__", json.dumps(game_data, ensure_ascii=False))
        .replace("__DOC_OPEN__", doc_open)
        .replace("__DOC_CLOSE__", doc_close)
    )
    if full_document:
        html = html.replace("</style>\n<div", "</style>\n</head>\n<body>\n<div")
        html = html.replace("</script>\n</html>", "</script>\n</body>\n</html>")
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story-id", type=int, default=0)
    parser.add_argument("--story-dir", default="StoryFiles")
    parser.add_argument("--out-dir", default="WebPlayer")
    parser.add_argument(
        "--artifact-out",
        default=None,
        help="Also write a body-only HTML fragment (for embedding) to this path.",
    )
    args = parser.parse_args()

    game_data = build_game_data(args.story_id, args.story_dir)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"story_{args.story_id}_web_player.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(render_html(game_data, full_document=True))
    print(f"✅ Playable web build saved to: {out_path}")
    print(f"   Scenes: {len(game_data['scenes'])}, hero: {game_data['hero']}")
    for sc in game_data["scenes"]:
        print(
            f"   - {sc['title']} [{sc['base']}"
            + (f" + {','.join(sc['patch'])}" if sc["patch"] else "")
            + f"] objects: {len(sc['objects'])}"
        )

    if args.artifact_out:
        with open(args.artifact_out, "w", encoding="utf-8") as f:
            f.write(render_html(game_data, full_document=False))
        print(f"✅ Fragment saved to: {args.artifact_out}")


if __name__ == "__main__":
    main()
