"""Download one small public-domain miniature per scene from Wikimedia Commons, with its caption and licence."""
import hashlib, json, re, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
UA = {"User-Agent": "manuscript-vision-eval/1.0 (research script)"}
API = "https://commons.wikimedia.org/w/api.php"
OUT = Path("images"); OUT.mkdir(exist_ok=True)
def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(45 * (attempt + 1))  # the site asked for fewer requests
def get(params):
    return json.loads(fetch(API + "?" + urllib.parse.urlencode({**params, "format": "json"})))
# scene id, search words, words one of which the caption must contain
SCENES = [
    ("annunciation", "Annunciation", ["annunciation"]),
    ("visitation", "Visitation", ["visitation"]),
    ("nativity", "Nativity", ["nativity"]),
    ("shepherds", "Annunciation to the Shepherds", ["shepherd"]),
    ("magi", "Adoration of the Magi", ["magi"]),
    ("presentation", "Presentation in the Temple", ["presentation"]),
    ("flight", "Flight into Egypt", ["flight into egypt"]),
    ("coronation", "Coronation of the Virgin", ["coronation"]),
    ("crucifixion", "Crucifixion", ["crucifixion"]),
    ("pentecost", "Pentecost", ["pentecost"]),
    ("pieta", "Pietà", ["pietà", "pieta", "lamentation"]),
    ("last_judgment", "Last Judgment", ["last judg"]),
    ("david", "King David penitent prayer", ["david"]),
    ("bathsheba", "Bathsheba", ["bathsheba"]),
    ("george", "Saint George dragon", ["george"]),
    ("catherine", "Saint Catherine of Alexandria", ["catherine", "katherine"]),
    ("christopher", "Saint Christopher", ["christopher"]),
    ("michael", "Saint Michael archangel", ["michael"]),
    ("john_patmos", "Saint John on Patmos", ["patmos"]),
    ("burial", "Office of the Dead burial funeral", ["burial", "funeral", "office of the dead"]),
    ("innocents", "Massacre of the Innocents", ["innocents"]),
    ("entombment", "Entombment of Christ", ["entombment"]),
]
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()
manifest = json.loads(Path("manifest.json").read_text()) if Path("manifest.json").exists() else []
used = {" ".join(re.sub(r"[^a-z]+", " ", m["title"].lower()).split()[:3]) for m in manifest}
done = {m["id"] for m in manifest}
for number, (sid, words, must) in enumerate(SCENES, 1):
    if sid in done:
        continue
    time.sleep(6)
    res = get({"action": "query", "generator": "search", "gsrnamespace": 6, "gsrlimit": 15,
               "gsrsearch": f'{words} "book of hours" miniature filetype:bitmap',
               "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiurlwidth": 700})
    pages = sorted((res.get("query", {}).get("pages", {}) or {}).values(), key=lambda p: p.get("index", 0))
    chosen = None
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        title = p["title"][5:]; desc = clean(md.get("ImageDescription", {}).get("value", ""))
        lic = md.get("LicenseShortName", {}).get("value", "")
        caption = f"{title} {desc}".lower()
        source = re.sub(r"[^a-z]+", " ", title.lower()).split()[:3]
        key = " ".join(source)
        if lic not in ("Public domain", "CC0") or (ii.get("width") or 0) < 500 or not ii.get("thumburl"):
            continue
        if not any(m in caption for m in must) or key in used:
            continue
        chosen = (p, ii, title, desc, lic, key); break
    if not chosen:
        print(f"{sid}: NO CANDIDATE"); continue
    p, ii, title, desc, lic, key = chosen; used.add(key)
    time.sleep(3)
    data = fetch(ii["thumburl"])
    name = f"{number:02d}_{sid}.jpg"; (OUT / name).write_bytes(data)
    manifest.append({"id": sid, "file": name, "title": title, "caption": desc[:400], "licence": lic,
                     "page": ii.get("descriptionurl"), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    print(f"{sid}: {len(data)//1024} KB | {lic} | {title[:90]}", flush=True)
    Path("manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
Path("manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print(len(manifest), "images,", sum(m["bytes"] for m in manifest)//1024, "KB in all")
