===========================================================
  OpenWebUI -> InvokeAI Adapter
===========================================================

Bridges Open WebUI's image-generation feature to a running
InvokeAI instance. Open WebUI talks to it as if it were the
OpenAI Images API; the adapter translates each request into
a Flux txt2img graph and enqueues it on InvokeAI.

The chat user only supplies a prompt. Everything else
(model, LoRAs, steps, dimensions, scheduler, guidance,
seed) is locked to the values in adapter_config.txt.

  Open WebUI (other PC) ---HTTP---> Adapter (this PC) ---> InvokeAI (this PC)

-----------------------------------------------------------
  ONE-TIME SETUP   (on THIS machine — the InvokeAI host)
-----------------------------------------------------------
  1. Make sure InvokeAI is running locally.
     Default URL in config: http://127.0.0.1:9091
  2. Open adapter_config.txt and set:
       [model] name      = your FLUX model
       [lora_*]          = any LoRAs you want locked in
       [settings]        = steps, size, guidance, etc.
     Defaults are fine to start.
  3. Double-click setup_venv.bat
     (creates .venv and installs FastAPI + uvicorn + requests).

-----------------------------------------------------------
  RUNNING
-----------------------------------------------------------
  Double-click run_adapter.bat
  (or:  call .venv\Scripts\activate.bat && python openwebui_adapter.py)

  By default it binds to 0.0.0.0:9092 — reachable from any
  other machine on your LAN.

  *** Windows Firewall ***
  The first time it starts, Windows will pop up a dialog asking
  whether to allow Python through the firewall. CHECK "Private
  networks" (and "Domain" if applicable) and click Allow.
  Without this the other machine can't reach it.

-----------------------------------------------------------
  FIND THIS MACHINE'S LAN IP
-----------------------------------------------------------
  Open a Command Prompt and run:
      ipconfig
  Look for "IPv4 Address" under your active adapter.
  Example seen on this PC at setup time: 192.168.1.100

  The adapter also prints the URL Open WebUI should use
  in its startup banner — easiest to just copy that.

-----------------------------------------------------------
  OPEN WEBUI CONFIGURATION   (on the OTHER machine)
-----------------------------------------------------------
  Admin Panel  ->  Settings  ->  Images

    Image Generation Engine : OpenAI
    OpenAI API Base URL     : http://<this-PC-LAN-IP>:9092/v1
                              (e.g.  http://192.168.1.100:9092/v1)
    OpenAI API Key          : sk-local      (must match [server] api_key)
    Default Model           : your FLUX model name in InvokeAI
                              (e.g. "++Flux Dev1")  — overrides [model] name
                              Or leave it as a placeholder and set the
                              model in adapter_config.txt instead.
    Image Size              : 1024x1024 (or whatever) — overrides
                              width/height in adapter_config.txt

  Then enable Image Generation. In a chat use the image button
  (or the "/image <prompt>" command, depending on Open WebUI version).

-----------------------------------------------------------
  PUT EVERYTHING IN OPEN WEBUI INSTEAD OF THE TXT
-----------------------------------------------------------
  In  Admin Panel -> Settings -> Images -> Additional Parameters
  you can put a JSON object that overrides anything from the txt.
  All keys are optional — only include what you want to change.

  Example:
  {
    "steps": 30,
    "guidance": 4.5,
    "scheduler": "dpmpp_2m",
    "seed": -1,
    "width": 1024,
    "height": 1024,
    "loras": [
      "MyLora:0.8",
      "AnotherLora:0.5"
    ]
  }

  Accepted keys (and aliases):
    model                   -> top-level "Model" field also works
    size       "WxH"        -> top-level "Image Size" field also works
    width, height           -> int
    num_steps  /  steps     -> int
    guidance   /  cfg_scale -> float
    scheduler  /  sampler   -> string
    seed                    -> int (-1 = random)
    t5_max_seq_len          -> int
    vae                     -> VAE submodel name        (default: "ae")
    t5_encoder              -> T5 submodel name         (default: "t5_base_encoder")
    clip_embed              -> CLIP embed submodel name (default: "clip-vit-large-patch14")
    loras                   -> list of "name:weight" strings, OR
                               list of {"name": "...", "weight": 0.8}
                               Each entry uses its own slot (max 4).

  Priority (highest wins):
    1. Top-level Model / Image Size fields in Open WebUI
    2. Additional Parameters JSON
    3. adapter_config.txt baseline

  This means: if you set everything in Open WebUI, you can leave
  adapter_config.txt at defaults forever. The txt is just a fallback.

-----------------------------------------------------------
  EDITING DEFAULTS
-----------------------------------------------------------
  Edit adapter_config.txt at any time. Settings are re-read
  on every request — no restart needed for [settings],
  [model], or [lora_*] changes.

  Restart the adapter only when changing [server] host/port
  or [invokeai] url.

-----------------------------------------------------------
  TROUBLESHOOTING
-----------------------------------------------------------
  * "Connection refused" / "Couldn't reach the server" in Open WebUI
      - Adapter not running, or
      - Wrong IP/port in Open WebUI, or
      - Windows Firewall blocking. Check Windows Defender
        Firewall -> Allow an app -> make sure Python is allowed
        on Private networks.

  * "Cannot reach InvokeAI" (in adapter terminal)
      InvokeAI isn't running on this PC, or the URL in
      [invokeai] is wrong. The adapter prints which URL it tried.

  * "No FLUX main model installed"
      Need at least one Flux model installed in InvokeAI.

  * Generation timed out
      Increase poll_timeout in [settings] (seconds).

  * Open WebUI says "401 Unauthorized"
      The "OpenAI API Key" field in Open WebUI must match
      [server] api_key in adapter_config.txt exactly.

  * Want logs?  The adapter prints every request, the queued
    item id, and completion to its terminal window.
===========================================================
