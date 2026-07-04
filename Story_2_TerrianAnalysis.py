import json
import time

from llm_cli import llm_generate, extract_json  # claude/codex/gemini CLI, no API key needed


STORY_ID = 0

# --- Config ---
INPUT_FILE = "StoryFiles/"+str(STORY_ID)+"_adventure_scene_output_FIXED.json"
OUTPUT_FILE = "StoryFiles/"+str(STORY_ID)+"_object_affordance_langchain.json"


# --- Prompt Template ---
template = """
You are an expert in game design and spatial reasoning. Classify each object below by its affordance level and suggest the most appropriate terrain type for placement.

Use the following affordance levels:
- 0: Terrain
- 1: Environmental Object
- 2: Interactive Object
- 3: Item / Collectible
- 4: Character
- -1: Effect / Ambient / Unknown

Return a JSON array like:
[
  {{
    "object": "object name",
    "affordance_level": 1,
    "category": "Environmental Object",
    "suggested_terrain": "concrete",
    "confidence": 0.9
  }},
  ...
]

Return ONLY the JSON array, with no extra commentary.

Scene: {scene_title}
Objects:
{object_list}
"""

# --- Load input data ---
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# --- Process each scene ---
scene_affordances = []
global_obj_map = {}

for tf in data["time_frames"]:
    title = tf["title"]
    objects = set()

    for rel in tf["scene_relations"]:
        if "[" in rel and "]" in rel:
            pre, post = rel.split("[", 1)
            o1 = pre.strip()
            o2 = post.split("]", 1)[-1].strip()
            objects.update([o1, o2])

    sorted_objs = sorted(objects)
    print(f"🔍 Processing: {title} ({len(sorted_objs)} objects)")

    # Run LLM via CLI
    try:
        response = llm_generate(template.format(
            scene_title=title,
            object_list="\n".join(sorted_objs)
        ))
        parsed = extract_json(response)
    except Exception as e:
        print(f"⚠️ Error parsing scene '{title}':", e)
        parsed = []

    # Save per-scene
    scene_affordances.append({
        "scene_title": title,
        "objects": parsed
    })

    # Update global
    for obj in parsed:
        global_obj_map[obj["object"]] = obj

# --- Save output ---
output_data = {
    "global_object_affordances": global_obj_map,
    "per_scene_affordances": scene_affordances
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=2, ensure_ascii=False)

print(f"✅ Saved affordance output to {OUTPUT_FILE}")
