"""Build a blind human-verification page for repairs (images GenEval says were fixed).

Samples N repairs per method (original wrong -> edited right), shuffles them together so the
reviewer cannot tell which method produced each one, and writes a folder that opens offline:

  index.html        prompt + original + edited image per item; two questions; autosaves in the
                    browser; "Download labels CSV" exports the answers
  img/              copied images (<id>_before.png, <id>_after.png)
  key.json          item id -> method and image ids (do not open while labeling)

Then: python summarize_human_check.py --labels human_check_labels.csv --key <out>/key.json
"""
import argparse
import html
import json
import random
import shutil
from pathlib import Path

from oracle_instructions import image_key


def load(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[image_key(r["filename"])] = r
    return out


def image_path(root, key):
    p = Path(root) / f"{key[0]:05d}" / "samples" / f"{key[1]:04d}.png"
    if not p.exists():
        raise SystemExit(f"Missing image: {p}")
    return p


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Human check</title>
<style>
:root{--ink:#111;--muted:#666;--line:#ddd;--bg:#fafaf8;--card:#fff;--accent:#2a78d6}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;color:var(--ink);background:var(--bg)}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;
gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
header b{font-size:16px}#progress{color:var(--muted)}button{font:inherit;padding:6px 12px;border:1px solid var(--line);
border-radius:6px;background:#fff;cursor:pointer}button.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
main{max-width:1100px;margin:0 auto;padding:16px}.rules{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:16px}
.card.done{border-left:4px solid #1baf7a}.prompt{font-size:18px;margin:2px 0 10px}.id{color:var(--muted);font-size:13px}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:12px}.imgs figure{margin:0}.imgs img{width:100%;max-height:44vh;object-fit:contain;background:#eee;border-radius:4px;border:1px solid var(--line)}
figcaption{font-size:13px;color:var(--muted);margin-top:4px}.q{margin-top:10px;display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.q span.label{min-width:280px;font-weight:600}label{cursor:pointer}textarea{width:100%;margin-top:8px;font:inherit;padding:6px;
border:1px solid var(--line);border-radius:6px}@media(max-width:700px){.imgs{grid-template-columns:1fr}.q span.label{min-width:0}}
</style></head><body>
<header><b>Human check</b><span id="progress"></span>
<button class="primary" onclick="downloadCSV()">Download labels CSV</button>
<button onclick="jumpNext()">Next unlabeled</button></header>
<main>
<div class="rules"><b>For each item</b>, judge only the <b>edited</b> image against the prompt.
<br>1. <b>Satisfies the whole prompt?</b> Every object, count, color and relation in the prompt is clearly present.
<br>2. <b>Acceptable image?</b> No obvious artifacts, pasted-looking objects or destroyed scene compared with the original.
<br>Answers save automatically in this browser. Download the CSV when finished.</div>
__CARDS__
</main>
<script>
const KEY = "human_check___TAG__";
const ids = __IDS__;
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} render(); }
function setAns(id, q, v) { state[id] = state[id] || {}; state[id][q] = v; save(); }
function setNote(id, v) { state[id] = state[id] || {}; state[id].note = v; try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function complete(id) { const s = state[id] || {}; return s.prompt && s.quality; }
function render() {
  let n = 0;
  for (const id of ids) {
    const s = state[id] || {};
    for (const q of ["prompt", "quality"]) {
      document.querySelectorAll(`input[name="${q}_${id}"]`).forEach(el => { el.checked = el.value === s[q]; });
    }
    const ta = document.getElementById("note_" + id); if (ta && document.activeElement !== ta) ta.value = s.note || "";
    const card = document.getElementById("card_" + id); card.classList.toggle("done", !!complete(id));
    if (complete(id)) n++;
  }
  document.getElementById("progress").textContent = `${n} / ${ids.length} labeled`;
}
function jumpNext() { const id = ids.find(i => !complete(i)); if (id) document.getElementById("card_" + id).scrollIntoView({behavior: "smooth"}); }
function downloadCSV() {
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const rows = [["item", "satisfies_prompt", "acceptable_image", "note"]];
  for (const id of ids) { const s = state[id] || {}; rows.push([id, s.prompt || "", s.quality || "", s.note || ""]); }
  const blob = new Blob([rows.map(r => r.map(esc).join(",")).join("\\n") + "\\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "human_check_labels.csv"; a.click();
}
render();
</script></body></html>
"""

CARD = """<section class="card" id="card_{id}"><div class="id">Item {id}</div>
<div class="prompt">{prompt}</div>
<div class="imgs"><figure><img loading="lazy" src="img/{id}_before.png" alt="Original image"><figcaption>Original</figcaption></figure>
<figure><img loading="lazy" src="img/{id}_after.png" alt="Edited image"><figcaption>Edited (judge this one)</figcaption></figure></div>
<div class="q"><span class="label">1. Edited image satisfies the whole prompt?</span>
<label><input type="radio" name="prompt_{id}" value="yes" onchange="setAns('{id}','prompt','yes')"> Yes</label>
<label><input type="radio" name="prompt_{id}" value="no" onchange="setAns('{id}','prompt','no')"> No</label>
<label><input type="radio" name="prompt_{id}" value="unsure" onchange="setAns('{id}','prompt','unsure')"> Unsure</label></div>
<div class="q"><span class="label">2. Edited image is acceptable?</span>
<label><input type="radio" name="quality_{id}" value="yes" onchange="setAns('{id}','quality','yes')"> Yes</label>
<label><input type="radio" name="quality_{id}" value="no" onchange="setAns('{id}','quality','no')"> No</label></div>
<textarea id="note_{id}" rows="1" placeholder="Optional note" oninput="setNote('{id}',this.value)"></textarea></section>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before-results", type=Path, required=True, help="GenEval JSONL of the original images")
    p.add_argument("--before-run", type=Path, required=True, help="Folder of the original images")
    p.add_argument("--method", nargs=3, action="append", required=True, metavar=("NAME", "AFTER_RESULTS", "AFTER_DIR"),
                   help="Method name, its GenEval JSONL after editing, and its edited-image folder (…/after)")
    p.add_argument("--n", type=int, default=50, help="Repairs sampled per method")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude", type=Path, nargs="*", default=[],
                   help="key.json files of earlier rounds: their (method, image) pairs are not sampled again")
    p.add_argument("--allow-fewer", action="store_true",
                   help="If a method has fewer than --n eligible repairs, take all of them instead of stopping")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to reuse {a.out}; choose a new folder")
    before = load(a.before_results)
    done = set()
    for f in a.exclude:
        done |= {(it["method"], tuple(it["key"])) for it in json.loads(f.read_text())["items"]}
    rng = random.Random(a.seed)
    items = []
    for name, results, after_dir in a.method:
        after = load(results)
        if set(after) != set(before):
            raise SystemExit(f"{results} covers different images than the baseline")
        repairs = sorted(k for k in before if not before[k]["correct"] and after[k]["correct"]
                         and (name, k) not in done)
        n = a.n
        if len(repairs) < n:
            if not a.allow_fewer:
                raise SystemExit(f"{name}: only {len(repairs)} eligible repairs, fewer than --n {n} (see --allow-fewer)")
            n = len(repairs)
        for key in rng.sample(repairs, n):
            items.append(dict(method=name, key=list(key), prompt=before[key]["prompt"], tag=before[key]["tag"],
                              before=str(image_path(a.before_run, key)), after=str(image_path(after_dir, key))))
        print(f"{name}: {len(repairs)} eligible repairs (after exclusions), sampled {n}")
    rng.shuffle(items)
    (a.out / "img").mkdir(parents=True)
    cards = []
    for i, item in enumerate(items, 1):
        item["id"] = f"{i:03d}"
        shutil.copyfile(Path(item["before"]).resolve(), a.out / "img" / f"{item['id']}_before.png")
        shutil.copyfile(Path(item["after"]).resolve(), a.out / "img" / f"{item['id']}_after.png")
        cards.append(CARD.format(id=item["id"], prompt=html.escape(item["prompt"])))
    page = (PAGE.replace("__CARDS__", "\n".join(cards)).replace("__IDS__", json.dumps([it["id"] for it in items]))
            .replace("__TAG__", f"{a.seed}_{len(items)}"))
    (a.out / "index.html").write_text(page)
    (a.out / "key.json").write_text(json.dumps(dict(seed=a.seed, n_per_method=a.n, items=items), indent=1))
    print(f"{len(items)} blinded items -> {a.out / 'index.html'} (key in key.json; do not open while labeling)")


if __name__ == "__main__":
    main()