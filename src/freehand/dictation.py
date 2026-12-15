"""Voice dictation: discover audio->text models from catalog metadata and transcribe WAV clips."""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from freehand import connections, modelmetadata, session
from freehand.runtime import auth, providers
from freehand.runtime.agent import plan_signs

TIMEOUT_S = 45
MAX_AUDIO_BYTES = 25_000_000
FALLBACK_STATUSES = frozenset({400, 404, 405, 501})
TRANSCRIBE_PROMPT = (
    "Transcribe the spoken audio verbatim. Preserve technical terms, identifiers, file names, commands and mixed "
    "languages accurately. Return ONLY the transcribed text with natural punctuation, without commentary, quotes "
    "or answers to questions asked in the audio. If there is no intelligible speech, return nothing."
)
_route_cache: dict[tuple[str, str], str] = {}


class DictationError(ValueError):
    """A dictation problem safe to show in the interface without leaking provider internals or credentials."""

    def __init__(self, message: str, status: int = 400, code: str = "dictation_error") -> None:
        super().__init__(message)
        self.status, self.code = status, code


def enabled(settings: dict[str, Any]) -> bool:
    raw = settings.get("dictation")
    return not (isinstance(raw, dict) and raw.get("enabled") is False)


def validate(value: Any) -> dict[str, Any] | None:
    """Validate config.json's `dictation` field. None means automatic selection."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("dictation must be an object or null.")
    if unknown := set(value) - {"enabled", "connection", "model"}:
        raise ValueError(f"Unknown dictation setting: {', '.join(sorted(unknown))}.")
    if value.get("enabled") is False:
        return {"enabled": False}
    if "enabled" in value and value["enabled"] is not True:
        raise ValueError("dictation.enabled must be true or false.")
    conn, model = value.get("connection"), value.get("model")
    if not isinstance(conn, str) or not re.fullmatch(r"[A-Za-z0-9:_-]{1,80}", conn):
        raise ValueError("dictation.connection must be a valid connection ID.")
    if not isinstance(model, str) or not (1 <= len(model.strip()) <= 200):
        raise ValueError("dictation.model must be 1–200 characters.")
    if any(ord(c) < 32 or ord(c) == 127 for c in model):
        raise ValueError("dictation.model must not contain control characters.")
    return {"connection": conn, "model": model.strip()}


def _host(api_base: Any) -> str:
    return (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()


def _bare_slug(model: str) -> str:
    s = model.strip()
    return s[7:] if s.startswith("models/") else s


def _audio_tables(cache_root: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    root = session.models_cache() if cache_root is None else cache_root
    synced = modelmetadata.clean_audio(root.get("audio") if isinstance(root, dict) else None)
    return [t for t in (synced, modelmetadata.bundled_audio()) if t]


def audio_spec(model: str, *, api_base: Any = "", metadata: dict[str, Any] | None = None,
               tables: list[dict[str, Any]] | None = None) -> str | None:
    if not isinstance(model, str) or not model.strip():
        return None
    if isinstance(metadata, dict) and isinstance(metadata.get("output_modalities"), list):
        inp, out = metadata.get("input_modalities"), metadata["output_modalities"]
        if not isinstance(inp, list) or "audio" not in inp or "text" not in out:
            return None
        return f"{'stt' if set(inp) == {'audio'} else 'chat'}:{'a' if 'audio' in out else ''}:1:"
    return modelmetadata.audio_for(_audio_tables() if tables is None else tables, api_base, model)


def is_transcription_model(model: str, metadata: dict[str, Any] | None = None, *, api_base: Any = "") -> bool:
    return audio_spec(model, api_base=api_base, metadata=metadata) is not None


def route_mode(api_base: Any, model: str, metadata: dict[str, Any] | None = None) -> str:
    if cached := _route_cache.get((_host(api_base), model)):
        return cached
    tables = _audio_tables()
    if spec := audio_spec(model, api_base=api_base, metadata=metadata, tables=tables):
        return "chat" if spec.startswith("chat:") else "transcriptions"
    svc_models = modelmetadata.service_audio_models(tables, api_base)
    return "chat" if (svc_models and all(v.startswith("chat:") for v in svc_models.values())) else "transcriptions"


def _sort_models(models: list[str], *, api_base: Any = "", models_meta: dict[str, Any] | None = None,
                 tables: list[dict[str, Any]] | None = None) -> list[str]:
    active_tables = _audio_tables() if tables is None else tables
    known = models_meta or {}

    def key(name: str) -> tuple[Any, ...]:
        bare = _bare_slug(name)
        meta = known.get(name) or known.get(bare)
        spec = audio_spec(name, api_base=api_base, metadata=meta if isinstance(meta, dict) else None,
                          tables=active_tables)
        return (*(modelmetadata.audio_rank(spec) if spec else (2, True, True, 2, ())), bare.lower())

    return sorted(dict.fromkeys(models), key=key)


def _effective_config(config: dict[str, Any]) -> dict[str, Any]:
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    cfg: dict[str, Any] = {
        "provider": prov.name, "api_base": config.get("api_base") or prov.api_base,
        "auth": config.get("auth") or "auto", "api_key_env": config.get("api_key_env"),
        "gateway": config.get("gateway"), "model": config.get("model"),
    }
    cfg["api_key_env"] = providers.key_env(cfg, prov)
    if isinstance(gw := cfg.get("gateway"), dict) and gw.get("api_base"):
        cfg.update(api_base=gw["api_base"], api_key_env=gw.get("api_key_env"), auth="api_key")
    return cfg


def _token_for(cfg: dict[str, Any]) -> str | None:
    mode = cfg.get("auth") or "auto"
    if mode == "none":
        return None
    if mode == "google":
        if problem := auth.google_problem():
            raise DictationError(problem, 409, "dictation_unconfigured")
        return auth.google_token()
    env = str(cfg.get("api_key_env") or "")
    token = providers.api_key(env) if env else None
    if not token and not (_host(cfg.get("api_base")) in ("localhost", "127.0.0.1", "::1") and mode == "auto"):
        raise DictationError("Credentials for the selected dictation provider are unavailable.",
                             409, "dictation_unconfigured")
    return token


def _eligible_targets(settings: dict[str, Any],
                      tables: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    active_tables = _audio_tables() if tables is None else tables
    data = connections.materialize(settings)
    targets: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    active_id = data.get("active_connection")
    ordered = sorted(data["connections"].items(),
                     key=lambda item: (0 if item[0] == active_id else 1, item[1]["name"].lower()))
    for cid, profile in ordered:
        raw = profile["config"]
        prov = raw.get("provider") or providers.RESPONSES
        if prov in (providers.ANTHROPIC, providers.COPILOT) or (not raw.get("gateway") and plan_signs(raw)):
            continue
        if not connections.credential(raw).get("ready"):
            continue
        eff = _effective_config(raw)
        if not eff.get("api_base"):
            continue
        saved_list = profile.get("models") if isinstance(profile.get("models"), list) else None
        seen.add((_host(eff["api_base"]), eff.get("api_key_env") or "", eff.get("auth") or ""))
        targets.append({"id": cid, "name": profile["name"], "config": eff,
                        "saved_models": saved_list, "source_tier": 0 if cid == active_id else 1})

    saved_keys = auth.Store().api_keys()
    for sname, spec in session.SERVICES.items():
        if spec.get("provider") in (providers.ANTHROPIC, providers.COPILOT) or "{" in str(spec.get("api_base") or ""):
            continue
        env = spec.get("api_key_env")
        if not env or not (os.environ.get(env) or saved_keys.get(env)):
            continue
        eff = _effective_config({**spec, "auth": "api_key"})
        if not modelmetadata.service_audio_models(active_tables, eff["api_base"]):
            continue
        ident = (_host(eff["api_base"]), eff.get("api_key_env") or "", eff.get("auth") or "")
        if ident not in seen:
            seen.add(ident)
            targets.append({"id": f"service:{sname}", "name": spec["label"], "config": eff,
                            "saved_models": None, "source_tier": 2})
    return targets


def ready(settings: dict[str, Any]) -> bool:
    if not enabled(settings):
        return False
    try:
        saved = validate(settings.get("dictation"))
    except ValueError:
        saved = None
    targets = _eligible_targets(settings)
    if saved and saved.get("connection"):
        return any(t["id"] == saved["connection"] for t in targets)
    return bool(targets)


def options(*, fresh: bool = False, settings: dict[str, Any] | None = None,
            _targets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    from freehand import ui

    current = session.load_settings() if settings is None else settings
    try:
        saved = validate(current.get("dictation"))
    except ValueError:
        saved = None
    cache_root = session.models_cache()
    models_meta = cache_root.get("models") if isinstance(cache_root.get("models"), dict) else {}
    tables = _audio_tables(cache_root)
    targets = _eligible_targets(current, tables) if _targets is None else _targets

    groups: list[dict[str, Any]] = []
    auto_choice: dict[str, Any] | None = None
    best_key: tuple[Any, ...] | None = None
    for target in targets:
        cfg = target["config"]
        api_base = cfg.get("api_base")
        raw_models = list(ui.peek_models(cfg) or target.get("saved_models") or [])
        if fresh:
            try:
                raw_models = list(ui.list_models(cfg))
            except Exception:  # noqa: BLE001
                pass
        else:
            ui.warm_models(cfg)

        matched = [
            m for m in raw_models
            if audio_spec(m, api_base=api_base, tables=tables,
                          metadata=lm if isinstance(lm := (models_meta.get(m) or models_meta.get(_bare_slug(m))), dict)
                          else None)
        ]
        if not matched and (svc_models := modelmetadata.service_audio_models(tables, api_base)):
            cfg_model = str(cfg.get("model") or "")
            prefix = cfg_model.split("/", 1)[0] if "/" in cfg_model and not any("/" in m for m in svc_models) else ""
            matched = [f"{prefix}/{m}" if prefix else m for m in svc_models]
        models = _sort_models(matched, api_base=api_base, models_meta=models_meta, tables=tables)
        groups.append({"id": target["id"], "name": target["name"], "models": models})
        if models:
            top = models[0]
            tm = models_meta.get(top) or models_meta.get(_bare_slug(top))
            ts = audio_spec(top, api_base=api_base, metadata=tm if isinstance(tm, dict) else None, tables=tables)
            r = modelmetadata.audio_rank(ts) if ts else (2, True, True, 2, ())
            cand = (r[0], r[1], target.get("source_tier", 1), r[2], r[3], r[4])
            if best_key is None or cand < best_key:
                best_key, auto_choice = cand, {"connection": target["id"], "connection_name": target["name"],
                                               "model": top}

    is_on = enabled(current)
    resolved: dict[str, Any] | None = None
    missing = False
    if not is_on:
        mode = "off"
    elif saved and saved.get("connection") and saved.get("model"):
        mode = "manual"
        if found := next((g for g in groups if g["id"] == saved["connection"]), None):
            resolved = {"connection": found["id"], "connection_name": found["name"], "model": saved["model"]}
        else:
            missing = True
    else:
        mode, resolved = "auto", auto_choice
    return {"enabled": is_on, "ready": bool(is_on and resolved), "mode": mode,
            "saved": saved, "resolved": resolved, "missing": missing, "connections": groups}


def _multipart_wav(wav: bytes, model: str) -> tuple[bytes, str]:
    b = f"freehand-{uuid.uuid4().hex}"
    head = (
        f'--{b}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
        f'--{b}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="dictation.wav"\r\n'
        f'Content-Type: audio/wav\r\n\r\n'
    ).encode("utf-8")
    return head + wav + f"\r\n--{b}--\r\n".encode("utf-8"), f"multipart/form-data; boundary={b}"


def _extract_chat_text(payload: Any) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content
                       if isinstance(p, dict) and p.get("type") in ("text", "output_text", None)).strip()
    return ""


def _http_error(exc: Exception) -> DictationError:
    if isinstance(exc, urllib.error.HTTPError):
        code, detail = exc.code, ""
        try:
            err = json.loads(exc.read(8192).decode("utf-8", errors="replace")).get("error")
            detail = (err.get("message") if isinstance(err, dict) else err if isinstance(err, str) else "").strip()
        except Exception:  # noqa: BLE001
            detail = ""
        if len(detail) > 200 or any(s in detail.lower() for s in ("sk-", "bearer ", "api_key", "apikey")):
            detail = ""
        known = {
            401: (502, "Authentication failed for dictation (HTTP 401). Check your API key."),
            403: (502, "Access denied by the dictation service (HTTP 403)."),
            404: (502, "Transcription endpoint or model not found (HTTP 404). Choose another model in Settings."),
            413: (413, "The audio recording is too long for this model (HTTP 413)."),
            429: (502, "Dictation rate limit reached (HTTP 429). Try again in a moment."),
        }
        if code in known:
            return DictationError(known[code][1], known[code][0])
        return DictationError(f"Transcription failed (HTTP {code}){f': {detail}' if detail else '.'}", 502)
    if isinstance(exc, TimeoutError) or (isinstance(exc, urllib.error.URLError)
                                         and isinstance(exc.reason, TimeoutError)):
        return DictationError("Transcription timed out. Try a shorter clip or another model.", 504)
    if isinstance(exc, urllib.error.URLError):
        return DictationError("Could not reach the dictation service.", 502)
    return DictationError("Transcription failed.", 502)


def _send_audio_request(api_base: str, token: str | None, model: str, wav: bytes, mode: str) -> dict[str, Any]:
    headers = {"User-Agent": auth.USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if mode == "transcriptions":
        body, headers["Content-Type"] = _multipart_wav(wav, model)
        url = f"{api_base}/audio/transcriptions"
    else:
        audio_part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode("ascii"),
                                                             "format": "wav"}}
        payload = {"model": model, "temperature": 0,
                   "messages": [{"role": "user", "content": [{"type": "text", "text": TRANSCRIBE_PROMPT}, audio_part]}]}
        body, headers["Content-Type"] = json.dumps(payload).encode("utf-8"), "application/json"
        url = f"{api_base}/chat/completions"

    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers, method="POST"),
                                timeout=TIMEOUT_S) as resp:
        raw = resp.read(2_000_000)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {"text": raw.decode("utf-8", errors="replace").strip(), "model": model, "mode": mode}
    text = (str(parsed.get("text") or "").strip() if mode == "transcriptions" and isinstance(parsed, dict)
            else _extract_chat_text(parsed))
    return {"text": text, "model": model, "mode": mode}


def transcribe_wav(wav: bytes, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    if not wav or len(wav) < 44:
        raise DictationError("Audio clip is empty.", 400)
    if len(wav) > MAX_AUDIO_BYTES:
        raise DictationError("Audio clip exceeds the 25 MB limit.", 413)
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise DictationError("Audio clip must be WAV PCM.", 400)

    current = session.load_settings() if settings is None else settings
    if not enabled(current):
        raise DictationError("Voice dictation is turned off in Settings.", 409, "dictation_off")
    targets = _eligible_targets(current)
    info = options(fresh=False, settings=current, _targets=targets)
    if not info.get("resolved") and not info.get("missing") and targets:
        info = options(fresh=True, settings=current, _targets=targets)
    if not (resolved := info.get("resolved")):
        msg = ("The selected dictation provider is not connected. Choose another model in Settings."
               if info.get("missing") else "Connect an audio-capable provider in Settings to use voice dictation.")
        raise DictationError(msg, 409, "dictation_unconfigured")

    target = next((t for t in targets if t["id"] == resolved["connection"]), None)
    if not target:
        raise DictationError("No dictation provider is available.", 409, "dictation_unconfigured")
    cfg, model = target["config"], str(resolved["model"])
    token = _token_for(cfg)
    if not (api_base := str(cfg.get("api_base") or "").rstrip("/")):
        raise DictationError("The selected dictation connection has no API address.", 400)

    primary = route_mode(api_base, model)
    alternate = "chat" if primary == "transcriptions" else "transcriptions"
    try:
        return _send_audio_request(api_base, token, model, wav, primary)
    except urllib.error.HTTPError as exc:
        if exc.code not in FALLBACK_STATUSES:
            raise _http_error(exc) from None
        try:
            result = _send_audio_request(api_base, token, model, wav, alternate)
        except Exception:  # noqa: BLE001
            raise _http_error(exc) from None
        _route_cache[(_host(api_base), model)] = alternate
        return result
    except Exception as exc:  # noqa: BLE001
        raise _http_error(exc) from None


def transcribe_base64(encoded: Any, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(encoded, str) or not encoded.strip():
        raise DictationError("No audio data received.", 400)
    payload = encoded.strip().split(",", 1)[-1] if encoded.strip().startswith("data:") else encoded.strip()
    if len(payload) > (MAX_AUDIO_BYTES * 4 // 3) + 1024:
        raise DictationError("Audio clip exceeds the 25 MB limit.", 413)
    try:
        wav = base64.b64decode(payload, validate=True)
    except ValueError:
        raise DictationError("Invalid base64 audio data.", 400) from None
    return transcribe_wav(wav, settings=settings)
