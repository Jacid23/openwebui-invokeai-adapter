"""
===========================================================
  OpenWebUI -> InvokeAI Adapter
===========================================================

Exposes an OpenAI-compatible image-generation endpoint
(POST /v1/images/generations) and translates each request
into a Flux txt2img graph that gets enqueued on InvokeAI.

All defaults (model, LoRAs, steps, dimensions, scheduler,
guidance, seed) come from adapter_config.txt — the only
runtime variable is the prompt.

The config file is re-read on every request, so editing
defaults does not require restarting the adapter.

Open WebUI -> Admin Panel -> Settings -> Images:
    Engine:   OpenAI
    URL:      http://<host>:<port>/v1
    API Key:  whatever you set in [server] api_key
    Model:    invokeai-flux  (any string — it's just a label)
===========================================================
"""

import base64
import os
import socket
import sys
import time
import traceback
import uuid
from typing import Any, Optional

import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter_config.txt")


# ===========================================================
#  CONFIG LOADER  (mirrors lora_batch_tester format)
# ===========================================================

def load_config(path: str) -> dict:
    cfg = {
        "server": {"host": "0.0.0.0", "port": 9092, "api_key": "sk-local"},
        "invokeai": {"url": "http://127.0.0.1:9091"},
        "settings": {
            "width": 1024,
            "height": 1024,
            "num_steps": 20,
            "guidance": 4.0,
            "scheduler": "euler",
            "seed": -1,
            "t5_max_seq_len": 512,
            "poll_interval": 1.0,
            "poll_timeout": 600,
        },
        "model": {"name": ""},
        "encoders": {"vae": "", "t5_encoder": "", "clip_embed": ""},
        "lora_slots": [{"weight": 1.0, "names": []} for _ in range(4)],
    }

    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    section = None
    lora_idx = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue

            low = stripped.lower()
            if low.startswith("[") and low.endswith("]"):
                name = low[1:-1]
                if name.startswith("lora_"):
                    try:
                        lora_idx = int(name.split("_", 1)[1]) - 1
                    except (ValueError, IndexError):
                        lora_idx = None
                    section = "lora"
                else:
                    lora_idx = None
                    section = name
                continue

            key = None
            value = stripped
            if "=" in stripped:
                k, v = stripped.split("=", 1)
                key = k.strip().lower()
                value = v.strip()
                if "#" in value:
                    value = value[: value.index("#")].strip()

            if section == "server" and key:
                if key == "port":
                    cfg["server"]["port"] = int(value)
                elif key in ("host", "api_key"):
                    cfg["server"][key] = value
            elif section == "invokeai" and key == "url":
                cfg["invokeai"]["url"] = value
            elif section == "settings" and key:
                if key in ("width", "height", "t5_max_seq_len", "seed", "poll_timeout", "num_steps"):
                    cfg["settings"][key] = int(value)
                elif key in ("guidance", "poll_interval"):
                    cfg["settings"][key] = float(value)
                elif key == "scheduler":
                    cfg["settings"]["scheduler"] = value
            elif section == "model" and key == "name":
                cfg["model"]["name"] = value
            elif section == "encoders" and key in ("vae", "t5_encoder", "clip_embed"):
                cfg["encoders"][key] = value
            elif section == "lora" and lora_idx is not None and 0 <= lora_idx < 4:
                if key == "weight":
                    cfg["lora_slots"][lora_idx]["weight"] = float(value)
                elif key is None:
                    cfg["lora_slots"][lora_idx]["names"].append(value)

    return cfg


# ===========================================================
#  INVOKEAI CLIENT
# ===========================================================

def api_get(base_url: str, path: str) -> Any:
    r = requests.get(f"{base_url}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def find_models(all_models, model_type=None, base=None):
    out = all_models
    if model_type:
        out = [m for m in out if m.get("type") == model_type]
    if base:
        out = [m for m in out if m.get("base") == base]
    return out


def model_id(m):
    return {
        "key": m["key"],
        "hash": m.get("hash", "unknown"),
        "name": m["name"],
        "base": m["base"],
        "type": m["type"],
        "submodel_type": None,
    }


def _pick_by_name(candidates, requested_name, label):
    """Match the lora_batch_tester philosophy: try exact name, then
    partial (case-insensitive). If nothing requested or nothing matched,
    fall back to candidates[0] (first found) with a warning. Only fails
    when there are zero candidates of this type at all."""
    if not candidates:
        raise RuntimeError(f"No {label} model installed in InvokeAI")

    requested = (requested_name or "").strip()
    if not requested:
        return candidates[0]

    # Exact match
    for m in candidates:
        if m["name"] == requested:
            return m
    # Partial (case-insensitive)
    for m in candidates:
        if requested.lower() in m["name"].lower():
            print(f"  [info]  {label} '{requested}' -> '{m['name']}'  (partial match)")
            return m

    # Fall back to first available (lora_batch_tester behavior)
    avail = ", ".join(m["name"] for m in candidates)
    print(f"  [warn]  {label} '{requested}' not found, using '{candidates[0]['name']}'  (available: {avail})")
    return candidates[0]


def resolve_models(invoke_url: str, cfg: dict):
    data = api_get(invoke_url, "/api/v2/models/")
    all_models = data.get("models", [])

    # --- Main FLUX model ---
    flux_mains = find_models(all_models, model_type="main", base="flux")
    main_model = _pick_by_name(flux_mains, cfg["model"]["name"], "FLUX main")

    # --- Encoders / VAE (pinned by name in [encoders]) ---
    enc = cfg.get("encoders") or {}
    t5_candidates = find_models(all_models, model_type="t5_encoder")
    t5_model = _pick_by_name(t5_candidates, enc.get("t5_encoder", ""), "T5 encoder")
    clip_candidates = find_models(all_models, model_type="clip_embed")
    clip_model = _pick_by_name(clip_candidates, enc.get("clip_embed", ""), "CLIP embed")
    vae_candidates = find_models(all_models, model_type="vae", base="flux") or find_models(all_models, model_type="vae")
    vae_model = _pick_by_name(vae_candidates, enc.get("vae", ""), "VAE")

    # --- LoRAs ---
    flux_loras = find_models(all_models, model_type="lora", base="flux")
    matched_loras = []
    skipped = []
    for slot in cfg["lora_slots"]:
        if not slot["names"]:
            continue
        for n in slot["names"]:
            hits = [l for l in flux_loras if l["name"] == n]
            if not hits:
                hits = [l for l in flux_loras if n.lower() in l["name"].lower()]
            if hits:
                matched_loras.append((hits[0], slot["weight"]))
            else:
                skipped.append(n)
    if skipped:
        print(f"  [warn] LoRAs not found, skipped: {', '.join(skipped)}")

    return main_model, t5_model, clip_model, vae_model, matched_loras


# ===========================================================
#  GRAPH BUILDER  (Flux txt2img — same shape as the GUI emits)
# ===========================================================

def build_graph(prompt, main_model, t5_model, clip_model, vae_model, loras, cfg, seed_val):
    s = cfg["settings"]
    use_loras = len(loras) > 0

    # --- Nodes always present ---
    nodes = {
        "model_loader": {
            "id": "model_loader", "type": "flux_model_loader",
            "model": model_id(main_model),
            "t5_encoder_model": model_id(t5_model),
            "clip_embed_model": model_id(clip_model),
            "vae_model": model_id(vae_model),
            "is_intermediate": True, "use_cache": True,
        },
        "positive_prompt": {
            "id": "positive_prompt", "type": "string",
            "value": prompt, "is_intermediate": True, "use_cache": True,
        },
        "seed": {
            "id": "seed", "type": "integer",
            "value": seed_val, "is_intermediate": True, "use_cache": True,
        },
        "text_encoder": {
            "id": "text_encoder", "type": "flux_text_encoder",
            "is_intermediate": True, "use_cache": True,
        },
        "pos_cond_collect": {
            "id": "pos_cond_collect", "type": "collect",
            "is_intermediate": True, "use_cache": True,
        },
        "denoise": {
            "id": "denoise", "type": "flux_denoise",
            "width": s["width"], "height": s["height"],
            "num_steps": s["num_steps"], "guidance": s["guidance"],
            "scheduler": s["scheduler"],
            "cfg_scale": 1, "cfg_scale_start_step": 0, "cfg_scale_end_step": -1,
            "denoising_start": 0, "denoising_end": 1,
            "add_noise": True, "dype_preset": "off",
            "is_intermediate": True, "use_cache": True,
        },
        "core_metadata": {
            "id": "core_metadata", "type": "core_metadata",
            "generation_mode": "flux_txt2img",
            "width": s["width"], "height": s["height"],
            "steps": s["num_steps"], "scheduler": s["scheduler"],
            "model": model_id(main_model),
            "loras": [{"model": model_id(lm), "weight": lw} for lm, lw in loras],
            "vae": model_id(vae_model),
            "guidance": s["guidance"], "dype_preset": "off",
            "t5_encoder": {k: t5_model.get(k, "unknown") for k in ("key", "hash", "name", "base", "type")},
            "clip_embed_model": {k: clip_model.get(k, "unknown") for k in ("key", "hash", "name", "base", "type")},
            "ref_images": [], "is_intermediate": True, "use_cache": True,
        },
        "vae_decode": {
            "id": "vae_decode", "type": "flux_vae_decode",
            "is_intermediate": False, "use_cache": False,
        },
    }

    # --- LoRA nodes (only when LoRAs are active) ---
    if use_loras:
        nodes["lora_collector"] = {
            "id": "lora_collector", "type": "collect",
            "is_intermediate": True, "use_cache": True,
        }
        nodes["lora_collection_loader"] = {
            "id": "lora_collection_loader", "type": "flux_lora_collection_loader",
            "is_intermediate": True, "use_cache": True,
        }
        for idx, (lm, lw) in enumerate(loras):
            nodes[f"lora_selector_{idx}"] = {
                "id": f"lora_selector_{idx}", "type": "lora_selector",
                "lora": model_id(lm), "weight": lw,
                "is_intermediate": True, "use_cache": True,
            }

    # --- Edges always present ---
    edges = [
        {"source": {"node_id": "positive_prompt", "field": "value"},  "destination": {"node_id": "text_encoder", "field": "prompt"}},
        {"source": {"node_id": "seed",            "field": "value"},  "destination": {"node_id": "denoise",      "field": "seed"}},
        {"source": {"node_id": "model_loader",    "field": "max_seq_len"}, "destination": {"node_id": "text_encoder", "field": "t5_max_seq_len"}},
        {"source": {"node_id": "text_encoder",    "field": "conditioning"}, "destination": {"node_id": "pos_cond_collect", "field": "item"}},
        {"source": {"node_id": "pos_cond_collect","field": "collection"},   "destination": {"node_id": "denoise",          "field": "positive_text_conditioning"}},
        {"source": {"node_id": "model_loader",    "field": "vae"},    "destination": {"node_id": "denoise",      "field": "controlnet_vae"}},
        {"source": {"node_id": "denoise",         "field": "latents"},"destination": {"node_id": "vae_decode",   "field": "latents"}},
        {"source": {"node_id": "model_loader",    "field": "vae"},    "destination": {"node_id": "vae_decode",   "field": "vae"}},
        {"source": {"node_id": "seed",            "field": "value"},  "destination": {"node_id": "core_metadata","field": "seed"}},
        {"source": {"node_id": "positive_prompt", "field": "value"},  "destination": {"node_id": "core_metadata","field": "positive_prompt"}},
        {"source": {"node_id": "core_metadata",   "field": "metadata"},"destination": {"node_id": "vae_decode",  "field": "metadata"}},
    ]

    if use_loras:
        # model_loader → lora_collection_loader → text_encoder + denoise
        edges += [
            {"source": {"node_id": "lora_collector",       "field": "collection"},  "destination": {"node_id": "lora_collection_loader", "field": "loras"}},
            {"source": {"node_id": "model_loader",         "field": "transformer"}, "destination": {"node_id": "lora_collection_loader", "field": "transformer"}},
            {"source": {"node_id": "model_loader",         "field": "clip"},        "destination": {"node_id": "lora_collection_loader", "field": "clip"}},
            {"source": {"node_id": "model_loader",         "field": "t5_encoder"},  "destination": {"node_id": "lora_collection_loader", "field": "t5_encoder"}},
            {"source": {"node_id": "lora_collection_loader","field": "transformer"},"destination": {"node_id": "denoise",               "field": "transformer"}},
            {"source": {"node_id": "lora_collection_loader","field": "clip"},       "destination": {"node_id": "text_encoder",          "field": "clip"}},
            {"source": {"node_id": "lora_collection_loader","field": "t5_encoder"}, "destination": {"node_id": "text_encoder",          "field": "t5_encoder"}},
        ]
        for idx in range(len(loras)):
            edges.append({
                "source": {"node_id": f"lora_selector_{idx}", "field": "lora"},
                "destination": {"node_id": "lora_collector", "field": "item"},
            })
    else:
        # No LoRAs — model_loader wires directly to text_encoder and denoise
        edges += [
            {"source": {"node_id": "model_loader", "field": "transformer"}, "destination": {"node_id": "denoise",      "field": "transformer"}},
            {"source": {"node_id": "model_loader", "field": "clip"},        "destination": {"node_id": "text_encoder", "field": "clip"}},
            {"source": {"node_id": "model_loader", "field": "t5_encoder"},  "destination": {"node_id": "text_encoder", "field": "t5_encoder"}},
        ]

    return {"id": str(uuid.uuid4()), "nodes": nodes, "edges": edges}


# ===========================================================
#  ENQUEUE -> POLL -> FETCH
# ===========================================================

def find_image_name(session: dict) -> Optional[str]:
    """Walk session.results for a non-intermediate image output."""
    results = (session or {}).get("results") or {}
    for out in results.values():
        if not isinstance(out, dict):
            continue
        img = out.get("image")
        if isinstance(img, dict) and img.get("image_name"):
            return img["image_name"]
    return None


def generate_image(prompt: str, cfg: dict) -> bytes:
    invoke_url = cfg["invokeai"]["url"]
    main, t5, clip, vae, loras = resolve_models(invoke_url, cfg)

    seed_setting = cfg["settings"]["seed"]
    seed_val = seed_setting if seed_setting >= 0 else int(uuid.uuid4().int % (2**32))

    graph = build_graph(prompt, main, t5, clip, vae, loras, cfg, seed_val)
    payload = {
        "batch": {
            "batch_id": str(uuid.uuid4()),
            "origin": "openwebui_adapter",
            "destination": "openwebui_adapter",
            "data": None,
            "graph": graph,
            "workflow": None,
            "runs": 1,
        },
        "prepend": False,
    }

    print(f"  [enqueue] model={main['name']}  loras={len(loras)}  size={cfg['settings']['width']}x{cfg['settings']['height']}  steps={cfg['settings']['num_steps']}  seed={seed_val}")
    r = requests.post(f"{invoke_url}/api/v1/queue/default/enqueue_batch", json=payload, timeout=60)
    print(f"  [enqueue] response HTTP {r.status_code}")
    if r.status_code not in (200, 201):
        print(f"  [enqueue] ERROR body: {r.text[:1000]}")
        raise RuntimeError(f"Enqueue failed (HTTP {r.status_code}): {r.text[:500]}")
    enq = r.json()
    print(f"  [enqueue] response keys: {list(enq.keys())}")
    item_ids = enq.get("item_ids") or []
    if not item_ids:
        print(f"  [enqueue] full response: {enq}")
        raise RuntimeError(f"Enqueue returned no item_ids: {enq}")
    item_id = item_ids[0]
    print(f"  [queued]  item_id={item_id}")

    interval = cfg["settings"]["poll_interval"]
    timeout = cfg["settings"]["poll_timeout"]
    deadline = time.time() + timeout
    item = None
    while time.time() < deadline:
        r = requests.get(f"{invoke_url}/api/v1/queue/default/i/{item_id}", timeout=30)
        r.raise_for_status()
        item = r.json()
        status = item.get("status")
        if status == "completed":
            break
        if status in ("failed", "canceled"):
            err = item.get("error_message") or item.get("error_type") or "unknown"
            raise RuntimeError(f"Generation {status}: {err}")
        time.sleep(interval)
    else:
        raise RuntimeError(f"Generation timed out after {timeout}s (item {item_id})")

    session = item.get("session") or {}
    results = session.get("results") or {}
    print(f"  [poll]    status=completed  result_nodes={list(results.keys())[:8]}")
    image_name = find_image_name(session)
    if not image_name:
        # Dump result types to help diagnose
        for k, v in list(results.items())[:5]:
            print(f"  [debug]   result node={k}  keys={list(v.keys()) if isinstance(v, dict) else type(v)}")
        raise RuntimeError(f"Could not locate output image in session results for item {item_id}")
    print(f"  [done]    image={image_name}")

    r = requests.get(f"{invoke_url}/api/v1/images/i/{image_name}/full", timeout=60)
    r.raise_for_status()
    return r.content


# ===========================================================
#  FASTAPI APP  (OpenAI Images API surface)
# ===========================================================

app = FastAPI(title="OpenWebUI -> InvokeAI Adapter")


# Names Open WebUI tends to send as the "Model" placeholder — ignore these
# (only treat the model field as an override if the user typed a real name).
_MODEL_PLACEHOLDERS = {
    "", "invokeai-flux", "default", "dall-e-2", "dall-e-3",
    "gpt-image-1", "stable-diffusion", "sd",
}


def apply_overrides(cfg: dict, raw: dict) -> dict:
    """
    Merge per-request overrides on top of the loaded config.

    Sources, in priority (highest wins):
      1. Top-level fields in the request body (model, size)
      2. Anything in Open WebUI's "Additional Parameters" — these get
         flattened into the request body too, so they look the same
         to us:  num_steps / steps, guidance / cfg_scale, scheduler /
         sampler, seed, width, height, t5_max_seq_len, loras
      3. adapter_config.txt (the baseline)

    LoRA override format (any of):
      "loras": ["lora_name:0.8", "another_name"]
      "loras": [{"name": "lora_name", "weight": 0.8}, ...]
    Each LoRA gets its own slot — up to 4 total.
    """
    out = {
        "server": cfg["server"],
        "invokeai": cfg["invokeai"],
        "settings": dict(cfg["settings"]),
        "model": dict(cfg["model"]),
        "encoders": dict(cfg.get("encoders") or {"vae": "", "t5_encoder": "", "clip_embed": ""}),
        "lora_slots": [{"weight": s["weight"], "names": list(s["names"])} for s in cfg["lora_slots"]],
    }

    # --- Model name (top-level "model" field) ---
    m = raw.get("model")
    if isinstance(m, str):
        m = m.strip()
        if m and m.lower() not in _MODEL_PLACEHOLDERS:
            out["model"]["name"] = m

    # --- Size string "WxH" (top-level "size" field) ---
    size = raw.get("size")
    if isinstance(size, str) and "x" in size.lower():
        try:
            w, h = size.lower().split("x", 1)
            out["settings"]["width"] = int(w.strip())
            out["settings"]["height"] = int(h.strip())
        except (ValueError, TypeError):
            pass

    # --- Settings overrides (accept several aliases) ---
    aliases = {
        "width": "width",
        "height": "height",
        "num_steps": "num_steps",
        "steps": "num_steps",
        "guidance": "guidance",
        "cfg_scale": "guidance",
        "scheduler": "scheduler",
        "sampler": "scheduler",
        "seed": "seed",
        "t5_max_seq_len": "t5_max_seq_len",
    }
    int_keys = {"width", "height", "num_steps", "seed", "t5_max_seq_len"}
    float_keys = {"guidance"}
    for src_key, dst_key in aliases.items():
        if src_key not in raw or raw[src_key] is None:
            continue
        val = raw[src_key]
        try:
            if dst_key in int_keys:
                out["settings"][dst_key] = int(val)
            elif dst_key in float_keys:
                out["settings"][dst_key] = float(val)
            else:
                out["settings"][dst_key] = str(val)
        except (ValueError, TypeError):
            pass

    # --- Encoder overrides ---
    for enc_key in ("vae", "t5_encoder", "clip_embed"):
        v = raw.get(enc_key)
        if isinstance(v, str) and v.strip():
            out["encoders"][enc_key] = v.strip()

    # --- LoRAs override ---
    loras_in = raw.get("loras")
    if isinstance(loras_in, list):
        slots = [{"weight": 1.0, "names": []} for _ in range(4)]
        for i, item in enumerate(loras_in[:4]):
            if isinstance(item, str):
                s = item.strip()
                if not s:
                    continue
                if ":" in s:
                    name_part, weight_part = s.rsplit(":", 1)
                    try:
                        slots[i] = {"weight": float(weight_part), "names": [name_part.strip()]}
                        continue
                    except ValueError:
                        pass
                slots[i] = {"weight": 1.0, "names": [s]}
            elif isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if not name:
                    continue
                try:
                    weight = float(item.get("weight", 1.0))
                except (ValueError, TypeError):
                    weight = 1.0
                slots[i] = {"weight": weight, "names": [str(name)]}
        out["lora_slots"] = slots

    return out


def _check_auth(authorization: Optional[str], cfg: dict) -> None:
    expected = cfg["server"].get("api_key", "")
    if not expected:
        return
    provided = (authorization or "").strip()
    if provided.lower().startswith("bearer "):
        provided = provided[7:].strip()
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/v1/models")
def list_models(authorization: Optional[str] = Header(default=None)):
    cfg = load_config(CONFIG_FILE)
    _check_auth(authorization, cfg)
    return {
        "object": "list",
        "data": [{
            "id": "invokeai-flux",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "invokeai",
        }],
    }


@app.post("/v1/images/generations")
async def images_generations(request: Request, authorization: Optional[str] = Header(default=None)):
    base_cfg = load_config(CONFIG_FILE)
    _check_auth(authorization, base_cfg)

    try:
        raw = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be valid JSON")
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=400, detail="Missing or empty 'prompt' field")

    cfg = apply_overrides(base_cfg, raw)
    n = max(1, min(int(raw.get("n") or 1), 4))
    print(f"\n  [request] prompt={prompt[:80]!r}  n={n}  model={cfg['model']['name'] or '(auto)'}")

    images = []
    for _ in range(n):
        try:
            png_bytes = generate_image(prompt, cfg)
        except requests.ConnectionError:
            raise HTTPException(status_code=502, detail=f"Cannot reach InvokeAI at {cfg['invokeai']['url']}")
        except Exception as e:
            print(f"\n  [ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
        b64 = base64.b64encode(png_bytes).decode("ascii")
        images.append({"b64_json": b64})

    return {"created": int(time.time()), "data": images}


@app.get("/")
def root():
    return {"name": "openwebui-invokeai-adapter", "endpoints": ["/v1/models", "/v1/images/generations"]}


# ===========================================================
#  ENTRYPOINT
# ===========================================================

def main():
    try:
        cfg = load_config(CONFIG_FILE)
    except Exception as e:
        print(f"ERROR loading {CONFIG_FILE}: {e}")
        sys.exit(1)

    host = cfg["server"]["host"]
    port = cfg["server"]["port"]
    invoke_url = cfg["invokeai"]["url"]

    # Pre-flight: try to reach InvokeAI so we fail loudly at startup
    try:
        ver = api_get(invoke_url, "/api/v1/app/version")
        invoke_ver = ver.get("version", "?")
    except Exception as e:
        print(f"WARNING: cannot reach InvokeAI at {invoke_url} ({e})")
        print("         The adapter will start anyway; fix InvokeAI before sending requests.")
        invoke_ver = "unreachable"

    # Figure out which URL to advertise to remote Open WebUI clients
    if host in ("0.0.0.0", "::"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
            s.close()
        except Exception:
            lan_ip = socket.gethostbyname(socket.gethostname())
        advertised = f"http://{lan_ip}:{port}"
        bind_note = f"0.0.0.0:{port} (all interfaces)"
    else:
        advertised = f"http://{host}:{port}"
        bind_note = f"{host}:{port}"

    print("=" * 60)
    print("  OpenWebUI -> InvokeAI Adapter")
    print("=" * 60)
    print(f"  Listening on : {bind_note}")
    print(f"  InvokeAI     : {invoke_url}  (v{invoke_ver})")
    print(f"  Config file  : {CONFIG_FILE}")
    print("-" * 60)
    print("  In Open WebUI on the OTHER machine, go to")
    print("  Admin Panel  ->  Settings  ->  Images  and enter:")
    print(f"    Engine     : OpenAI")
    print(f"    API URL    : {advertised}/v1")
    print(f"    API Key    : {cfg['server']['api_key'] or '(none)'}")
    print(f"    Model      : invokeai-flux")
    print("-" * 60)
    print("  First run on Windows will pop up a Firewall dialog —")
    print("  allow it on Private networks so the other machine can reach it.")
    print("=" * 60)

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
