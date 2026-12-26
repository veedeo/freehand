"""Small, offline model capabilities shared by catalog sync and the connection editor."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
import urllib.parse

LIMITS = ("context_window", "max_output_tokens")
# Freehand's reasoning effort levels, in order; "none" turns thinking off where a model allows that.
LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORTS = ("low", "medium", "high", "xhigh", "max")      # what a model without published levels is offered
# A service decides which levels a model takes, so they are kept per service: by the host of its API address, or by
# the catalog's provider name where the catalog gives no address. Several names may serve one host, tried in order.
HOST_PROVIDERS = (("api.openai.com", "openai"), ("chatgpt.com", "openai"), ("api.anthropic.com", "anthropic"),
                  ("generativelanguage.googleapis.com", "google"), ("api.x.ai", "xai"), ("api.groq.com", "groq"),
                  ("api.mistral.ai", "mistral"), ("amazonaws.com", "amazon-bedrock"), ("openai.azure.com", "azure"),
                  ("services.ai.azure.com", "azure-cognitive-services"), ("services.ai.azure.com", "azure"),
                  ("aiplatform.googleapis.com", "google-vertex"),
                  ("aiplatform.googleapis.com", "google-vertex-anthropic"))


def clean(value: Any) -> dict[str, Any]:
    """Only public, well-formed capability fields may reach the connection editor."""
    if not isinstance(value, dict):
        return {}
    result = {k: value[k] for k in LIMITS if type(value.get(k)) is int and 0 < value[k] <= 100_000_000}
    modalities = value.get("input_modalities")
    if isinstance(modalities, list) and modalities and all(isinstance(m, str) and m for m in modalities):
        result["input_modalities"] = sorted(set(modalities))
    if type(value.get("reasoning")) is bool:
        result["reasoning"] = value["reasoning"]
    return result


def capabilities(info: dict[str, Any]) -> dict[str, Any]:
    limits = info.get("limit") if isinstance(info.get("limit"), dict) else {}
    modalities = info.get("modalities") if isinstance(info.get("modalities"), dict) else {}
    return clean({"context_window": limits.get("context"), "max_output_tokens": limits.get("output"),
                  "input_modalities": modalities.get("input"), "reasoning": info.get("reasoning")})


def build(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Keep exact IDs; add bare aliases only when they cannot shadow an exact ID.

    Different hosts publish different limits for the same ID. Use the smallest reported limit rather than let
    catalog iteration order pick a host's larger allowance. These remain editable suggestions, not service facts.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for provider in catalog.values():
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        for name, info in models.items():
            if isinstance(name, str) and name and isinstance(info, dict):
                entry = capabilities(info)
                if entry:
                    groups.setdefault(name, []).append(entry)
    aliases: dict[str, list[dict[str, Any]]] = {}
    for name, entries in groups.items():
        bare = name.rsplit("/", 1)[-1]
        if bare and bare not in groups:
            aliases.setdefault(bare, []).extend(entries)
    result = {}
    for name, entries in sorted({**groups, **aliases}.items()):
        merged: dict[str, Any] = {}
        for key in LIMITS:
            values = [entry[key] for entry in entries if key in entry]
            if values:
                merged[key] = min(values)
        inputs = [set(entry["input_modalities"]) for entry in entries if "input_modalities" in entry]
        if inputs:
            merged["input_modalities"] = sorted(set.intersection(*inputs))
        reasoning = [entry["reasoning"] for entry in entries if "reasoning" in entry]
        if reasoning:
            merged["reasoning"] = all(reasoning)
        result[name] = clean(merged)
    return result


def effort_levels(options: Any) -> str | None:
    """A model's levels as one string ("low high max"); "" when its reasoning cannot be set, None when unknown.
    A model that can only turn thinking on or off gets "none high": off, and on at the default level."""
    if not isinstance(options, list):
        return None
    if not options:
        return ""
    levels: set[str] = set()
    toggle = known = False
    for option in options:
        if isinstance(option, dict) and option.get("type") == "effort" and isinstance(option.get("values"), list):
            known = True
            levels.update(v for v in option["values"] if v in LEVELS)
        elif isinstance(option, dict) and option.get("type") == "toggle":
            known = toggle = True
    if not known:                                    # a token budget only: Freehand has no setting for it
        return None
    if toggle:
        levels.add("none")
        if levels == {"none"}:
            levels.add("high")
    return " ".join(level for level in LEVELS if level in levels)


def clean_efforts(value: Any) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        return {}
    return {service: {name: levels for name, levels in models.items()
                      if isinstance(name, str) and isinstance(levels, str)
                      and all(level in LEVELS for level in levels.split())}
            for service, models in value.items() if isinstance(service, str) and isinstance(models, dict)}


def build_efforts(catalog: dict[str, Any]) -> dict[str, dict[str, str]]:
    """{service: {model: levels}}, the service being an API host or, without an address, the provider's name."""
    result: dict[str, dict[str, str]] = {}
    for name, provider in sorted(catalog.items()):
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        api = provider.get("api")
        host = urllib.parse.urlparse(api).hostname if isinstance(api, str) else None
        service = result.setdefault(host or str(name), {})
        for model, info in models.items():
            levels = effort_levels(info.get("reasoning_options")) if isinstance(info, dict) else None
            if isinstance(model, str) and levels is not None:
                if model in service:                 # two providers on one host: only the levels both accept
                    levels = " ".join(v for v in service[model].split() if v in levels.split())
                service[model] = levels
    return {service: models for service, models in result.items() if models}


def efforts(tables: list[dict[str, dict[str, str]]], api_base: Any, model: str) -> list[str] | None:
    """The levels the service at *api_base* publishes for *model*: [] when they cannot be set, None when unknown."""
    host = (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()
    if not host or not model:
        return None
    services = [name for suffix, name in HOST_PROVIDERS if host == suffix or host.endswith("." + suffix)] + [host]
    plain = model.split("@", 1)[0]
    names = list(dict.fromkeys((model, plain, plain.rsplit("/", 1)[-1], plain + "@default")))
    for table in tables:
        for service in services:
            found = table.get(service) or {}
            for name in names:
                if name in found:
                    return found[name].split()
    return None


@lru_cache(maxsize=1)
def bundled_efforts() -> dict[str, dict[str, str]]:
    try:
        data = json.loads(Path(__file__).with_name("model-metadata.json").read_text(encoding="utf-8"))
        return clean_efforts(data.get("efforts") if isinstance(data, dict) else None)
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def bundled() -> dict[str, dict[str, Any]]:
    # No refresh here: installing, building and using Freehand must not depend on the catalog service being up.
    try:
        data = json.loads(Path(__file__).with_name("model-metadata.json").read_text(encoding="utf-8"))
        models = data.get("models") if isinstance(data, dict) else None
        return {name: clean(info) for name, info in models.items()} if isinstance(models, dict) else {}
    except (OSError, ValueError):
        return {}


def lookup(model: str) -> dict[str, Any]:
    return clean(bundled().get(model))


AUDIO_TYPES = (None, "chat", "transcription")
AUDIO_SERVICES = frozenset({
    *(provider for _, provider in HOST_PROVIDERS),
    "generativelanguage.googleapis.com", "aiplatform.googleapis.com",
    "api.openai.com", "api.groq.com", "api.mistral.ai", "openrouter.ai",
    "dashscope-intl.aliyuncs.com", "dashscope.aliyuncs.com",
})
_STREAM_TOKENS = frozenset({"realtime", "live", "streaming"})
_AUDIO_SPEC_RE = re.compile(r"^(?:stt|chat):[da]*:[012]:[0-9-]{0,10}$")


def audio_capability(model: str, info: Any) -> str | None:
    """Compact audio->text capability descriptor ('<role>:<flags>:<cost_tier>:<release_date>'), or None."""
    mod = info.get("modalities") if isinstance(info, dict) else None
    if not isinstance(mod, dict):
        return None
    inp, out, kind = set(mod.get("input") or ()), set(mod.get("output") or ()), info.get("type")
    if "audio" not in inp or "text" not in out or kind not in AUDIO_TYPES:
        return None
    if _STREAM_TOKENS & set(re.split(r"[-/_:.]", model.lower())):
        return None
    role = "stt" if (kind == "transcription" or inp == {"audio"}) else "chat"
    flags = ("d" if info.get("status") == "deprecated" else "") + ("a" if "audio" in out else "")
    cost_in = (info.get("cost") or {}).get("input") if isinstance(info.get("cost"), dict) else None
    tier = (0 if role == "stt" else 2 if isinstance(cost_in, (int, float)) and (cost_in == 0 or cost_in > 5.0)
            else 0 if isinstance(cost_in, (int, float)) and cost_in <= 1.0 else 1)
    return f"{role}:{flags}:{tier}:{str(info.get('release_date') or '')[:10]}"


def audio_rank(spec: str) -> tuple[int, bool, bool, int, tuple[int, ...]]:
    role, flags, tier, rel = spec.split(":", 3)
    return (0 if role == "stt" else 1, "d" in flags, "a" in flags, int(tier), tuple(-ord(c) for c in rel))


def clean_audio(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    valid = lambda d: {k: v for k, v in d.items()
                       if isinstance(k, str) and k and isinstance(v, str) and _AUDIO_SPEC_RE.match(v)}
    models = valid(value.get("models") if isinstance(value.get("models"), dict) else {})
    raw_svcs = value.get("services") if isinstance(value.get("services"), dict) else {}
    services = {s: kept for s, e in raw_svcs.items()
                if isinstance(s, str) and s and isinstance(e, dict) and (kept := valid(e))}
    return {"models": models, "services": services} if (models or services) else {}


def build_audio(catalog: dict[str, Any], *, all_services: bool = False) -> dict[str, Any]:
    """{'models': {bare_slug: spec}, 'services': {service: {slug: spec}}} for HTTP audio->text models."""
    known_vendors = {provider for _, provider in HOST_PROVIDERS}
    services: dict[str, dict[str, str]] = {}
    global_models: dict[str, str] = {}
    for name, provider in sorted(catalog.items()):
        ms = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(ms, dict):
            continue
        api = provider.get("api")
        host = (urllib.parse.urlparse(api).hostname or "").lower() if isinstance(api, str) else ""
        if host in ("127.0.0.1", "localhost", "::1") or "$" in host:
            host = ""
        svc = host or str(name)
        keep_svc = all_services or svc in AUDIO_SERVICES or str(name) in AUDIO_SERVICES
        for model, info in ms.items():
            if not isinstance(model, str) or not model or len(model) > 84 or not (cap := audio_capability(model, info)):
                continue
            if keep_svc:
                cur = services.setdefault(svc, {}).get(model)
                if cur is None or audio_rank(cap) < audio_rank(cur):
                    services[svc][model] = cap
            bare = model.rsplit("/", 1)[-1]
            if bare and (cap.startswith("stt:") or "d" not in cap.split(":", 2)[1]):
                gcur = global_models.get(bare)
                if gcur is None or audio_rank(cap) < audio_rank(gcur):
                    global_models[bare] = cap
            if "/" in model and cap.startswith("stt:") and not info.get("open_weights"):
                vendor, vbare = model.split("/", 1)
                if vendor in known_vendors and vbare:
                    services.setdefault(vendor, {}).setdefault(vbare, cap)
    trimmed_svcs: dict[str, dict[str, str]] = {}
    for svc, entries in sorted(services.items()):
        ranked = sorted(entries.items(), key=lambda kv: (audio_rank(kv[1]), kv[0]))
        kept = [(m, c) for m, c in ranked if c.startswith("stt:")]
        chats = [(m, c) for m, c in ranked if c.startswith("chat:") and "d" not in c.split(":", 2)[1]]
        kept.extend(chats)
        if kept:
            trimmed_svcs[svc] = dict(sorted(kept))
    return clean_audio({"models": dict(sorted(global_models.items())), "services": trimmed_svcs})


@lru_cache(maxsize=1)
def bundled_audio() -> dict[str, Any]:
    try:
        data = json.loads(Path(__file__).with_name("model-metadata.json").read_text(encoding="utf-8"))
        return clean_audio(data.get("audio") if isinstance(data, dict) else None)
    except (OSError, ValueError):
        return {}


def _audio_candidates(model: str, *, allow_bare: bool) -> list[str]:
    s = model.strip()[7:] if model.strip().startswith("models/") else model.strip()
    plain = s.split("@", 1)[0]
    hyph, dotted = re.sub(r"(?<=\d)\.(?=\d)", "-", plain), re.sub(r"(?<=\d)-(?=\d)", ".", plain)
    items = [s, plain, hyph, dotted]
    if allow_bare:
        items.extend([plain.rsplit("/", 1)[-1], hyph.rsplit("/", 1)[-1], dotted.rsplit("/", 1)[-1]])
    return [c for c in dict.fromkeys(items) if c]


def _services_for_host(api_base: Any) -> list[str]:
    host = (urllib.parse.urlparse(str(api_base or "")).hostname or "").lower()
    return ([name for suffix, name in HOST_PROVIDERS if host == suffix or host.endswith("." + suffix)] + [host]
            if host else [])


def service_audio_models(tables: list[dict[str, Any]], api_base: Any) -> dict[str, str]:
    services = _services_for_host(api_base)
    for table in tables:
        svc_map = table.get("services") if isinstance(table, dict) else None
        if isinstance(svc_map, dict):
            for svc in services:
                if svc_map.get(svc):
                    return dict(svc_map[svc])
    return {}


def audio_for(tables: list[dict[str, Any]], api_base: Any, model: str) -> str | None:
    if not isinstance(model, str) or not model.strip():
        return None
    services = _services_for_host(api_base)
    if services:
        for table in tables:
            svc_map = table.get("services") if isinstance(table, dict) else None
            if not isinstance(svc_map, dict):
                continue
            matched = [svc_map[s] for s in services if s in svc_map]
            if matched:
                for found in matched:
                    prefixed = any("/" in k for k in found)
                    allow_bare = not (prefixed and "/" in model.strip() and not model.strip().startswith("models/"))
                    for cand in _audio_candidates(model, allow_bare=allow_bare):
                        if cand in found:
                            return found[cand]
                if any(any("/" in k for k in found) for found in matched):
                    return None
    for table in tables:
        mod_map = table.get("models") if isinstance(table, dict) else None
        if isinstance(mod_map, dict) and mod_map:
            for cand in _audio_candidates(model, allow_bare=True):
                if cand in mod_map:
                    return mod_map[cand]
    return None
