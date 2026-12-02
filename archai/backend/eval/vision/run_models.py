"""Ask each vision model what each crop shows, through the app's own label analysis (same prompt, same crop preparation).

Usage, from archai/backend with the provider key in the environment:
  python run_models.py <eval dir> <model> [<model> ...]
Paces itself under the provider's 10 requests in 10 seconds; one request per crop and model, no retries by the client.
"""
import base64, json, sys, time, unicodedata
from pathlib import Path
from types import SimpleNamespace
from PIL import Image

from app.agents.label_analysis_agent import LabelAnalysisAgent
from app.config import settings

EVAL = Path(sys.argv[1]); MODELS = sys.argv[2:]
QUESTION = "What is the illustration depicting?"
def item_id(name: str) -> str:
    stem = Path(name).stem.split("_", 1)[1]
    return stem
crops = sorted((EVAL / "crops").iterdir())
last = [0.0]
def pace():
    wait = 1.3 - (time.time() - last[0])
    if wait > 0:
        time.sleep(wait)
    last[0] = time.time()
for model in MODELS:
    out = EVAL / f"answers_{model}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    settings.label_visual_model = model; settings.saia_label_analysis_model = model; settings.label_visual_fallback_model = model
    agent = LabelAnalysisAgent()
    for crop in crops:
        iid = item_id(crop.name)
        if iid in done:
            continue
        im = Image.open(crop); w, h = im.size
        payload = SimpleNamespace(question=QUESTION, label_name="Illustrations", image_b64=base64.b64encode(crop.read_bytes()).decode(),
                                  regions=[SimpleNamespace(region_id="r", bbox_xyxy=[0, 0, w, h], polygons=[])], filename="", describe_visually=True, page_text="")
        pace(); started = time.time()
        row = {"id": iid, "model": model}
        try:
            result = agent.run(payload)
            row.update(text=result.text, model_used=result.model_used, warnings=list(result.warnings or []), seconds=round(time.time() - started, 1))
        except Exception as exc:  # noqa: BLE001 - recorded, and read
            row.update(error=f"{type(exc).__name__}: {exc}"[:300], seconds=round(time.time() - started, 1))
            if "429" in str(exc) or "rate" in str(exc).lower():
                print("rate limited; stopping:", row["error"], flush=True); sys.exit(2)
        with out.open("a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(model, iid, row.get("seconds"), (row.get("text") or row.get("error") or "")[:70].replace("\n", " "), flush=True)
