"""Voice dictation model discovery, transcription routing and composer bar UI, using only local fake servers."""
from __future__ import annotations

import base64
import json
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import browser_ui as ui
import test_web_timeline as timeline
from freehand import connections, dictation, session
from freehand import ui as freehand_ui

page = timeline.page


def _make_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    frames = int(duration_s * sample_rate)
    samples = [int(0.35 * 32767 * math.sin(2 * math.pi * 440 * i / sample_rate)) for i in range(frames)]
    pcm = struct.pack(f"<{frames}h", *samples)
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ",
                         16, 1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", len(pcm))
    return header + pcm


def _install_synth_mic(page: Any, *, gain: float = 0.35, label: str = "Studio Mic") -> None:
    page.eval(f"""
      window.__lastConstraints = null;
      window.__micGain = {gain};
      window.__micLabel = {json.dumps(label)};
      navigator.mediaDevices.getUserMedia = async (constraints) => {{
        window.__lastConstraints = constraints;
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator(), amp = ctx.createGain();
        const dest = ctx.createMediaStreamDestination();
        osc.frequency.value = 400;
        amp.gain.value = window.__micGain;
        osc.connect(amp);
        amp.connect(dest);
        osc.start();
        for (const track of dest.stream.getTracks()) {{
          Object.defineProperty(track, "label", {{ value: window.__micLabel, configurable: true }});
          const origStop = track.stop.bind(track);
          track.stop = () => {{ origStop(); try {{ osc.stop(); ctx.close(); }} catch {{}} }};
        }}
        return dest.stream;
      }};
    """)


class _FakeAudioProvider:
    def __init__(self, models: list[str], transcript: str = "fix the failing test in server.py") -> None:
        self.models, self.transcript, self.calls = models, transcript, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if not self.path.endswith("/models"):
                    self.send_response(404)
                    self.end_headers()
                    return
                outer.calls.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
                body = json.dumps({"data": [{"id": m} for m in outer.models]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
                outer.calls.append({
                    "method": "POST", "path": self.path,
                    "content_type": self.headers.get("Content-Type") or "",
                    "auth": self.headers.get("Authorization"), "raw": raw,
                })
                if self.path.endswith("/audio/transcriptions"):
                    reply = {"text": outer.transcript}
                elif self.path.endswith("/chat/completions"):
                    reply = {"choices": [{"message": {"role": "assistant", "content": outer.transcript}}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_stt_provider():
    prov = _FakeAudioProvider([
        "gpt-5.6-sol", "claude-opus-5-5", "gpt-4o-mini-transcribe", "whisper-large-v3-turbo",
        "whisper-1", "gemini-3.8-flash", "gpt-realtime-2", "alibaba/wan-v2.6-t2v",
    ])
    try:
        yield prov
    finally:
        prov.close()


def test_metadata_filtering_excludes_text_only_realtime_and_video_models():
    assert dictation.is_transcription_model("gpt-4o-mini-transcribe")
    assert dictation.is_transcription_model("whisper-large-v3-turbo")
    assert dictation.is_transcription_model("voxtral-mini-latest")
    assert dictation.is_transcription_model("gemini-3.8-flash")
    assert not dictation.is_transcription_model("gpt-5.6-sol")
    assert not dictation.is_transcription_model("claude-opus-5-5")
    assert not dictation.is_transcription_model("gpt-realtime-2")
    assert not dictation.is_transcription_model("gemini-3.8-live")
    assert not dictation.is_transcription_model("alibaba/wan-v2.6-t2v")

    assert not dictation.is_transcription_model("openai/whisper-1", api_base="https://openrouter.ai/api/v1")
    assert dictation.is_transcription_model("google/gemini-3-8-flash", api_base="https://openrouter.ai/api/v1")
    assert dictation.route_mode("https://api.openai.com/v1", "gpt-4o-mini-transcribe") == "transcriptions"
    assert dictation.route_mode("https://api.groq.com/openai/v1", "whisper-large-v3-turbo") == "transcriptions"
    assert dictation.route_mode("https://openrouter.ai/api/v1", "google/gemini-3-8-flash") == "chat"
    assert dictation.route_mode("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash") == "chat"

    gem_base = "https://generativelanguage.googleapis.com/v1beta/openai"
    assert dictation.is_transcription_model("models/gemini-3.5-transcribe", api_base=gem_base)
    assert dictation.is_transcription_model("models/gemini-3.8-flash", api_base=gem_base)
    assert not dictation.is_transcription_model("models/gemini-3-pro-image", api_base=gem_base)
    assert not dictation.is_transcription_model("models/gemini-2.5-flash-native-audio-latest", api_base=gem_base)
    ranked = dictation._sort_models(
        ["models/gemini-3.8-flash", "models/gemini-2.5-flash", "models/gemini-3.5-transcribe"], api_base=gem_base
    )
    assert ranked[0] == "models/gemini-3.5-transcribe"

    # Brand-new models not yet in the catalog are classified directly from live /models architecture modalities.
    assert dictation.is_transcription_model(
        "brand-new-stt-v1", metadata={"input_modalities": ["audio"], "output_modalities": ["text"]}
    )
    assert not dictation.is_transcription_model(
        "brand-new-video-v1", metadata={"input_modalities": ["audio", "text"], "output_modalities": ["video"]}
    )


def test_options_and_transcribe_routes_support_stt_and_multimodal_chat(tmp_path, monkeypatch, fake_stt_provider):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    monkeypatch.setenv("CUSTOM_AUDIO_KEY", "test-only-audio-credential")
    freehand_ui._models_seen.clear()

    session.write_settings({
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "active_connection": "claude-main",
        "connections": {
            "claude-main": {
                "name": "Anthropic",
                "config": {"provider": "anthropic", "model": "claude-opus-5-5", "api_key_env": "CUSTOM_AUDIO_KEY"},
            },
            "audio-box": {
                "name": "Local Audio Gateway",
                "config": {
                    "provider": "openai-chat", "api_base": fake_stt_provider.api_base,
                    "auth": "api_key", "api_key_env": "CUSTOM_AUDIO_KEY", "model": "gpt-5.6-sol",
                },
            },
        },
    })

    opts = dictation.options(fresh=True)
    assert opts["enabled"] is True and opts["ready"] is True
    assert [g["id"] for g in opts["connections"]] == ["audio-box"]
    offered = opts["connections"][0]["models"]
    assert "gpt-4o-mini-transcribe" in offered and "whisper-large-v3-turbo" in offered
    assert "gemini-3.8-flash" in offered
    assert "gpt-5.6-sol" not in offered and "gpt-realtime-2" not in offered
    assert offered.index("gpt-4o-mini-transcribe") < offered.index("gemini-3.8-flash")

    encoded = base64.b64encode(_make_wav(0.45)).decode("ascii")
    res_stt = dictation.transcribe_base64(encoded)
    assert res_stt["mode"] == "transcriptions" and res_stt["text"] == "fix the failing test in server.py"
    post_call = next(c for c in reversed(fake_stt_provider.calls) if c["method"] == "POST")
    assert post_call["path"] == "/v1/audio/transcriptions"
    assert "multipart/form-data" in post_call["content_type"]
    assert b"RIFF" in post_call["raw"] and b"gpt-4o-mini-transcribe" in post_call["raw"]

    session.save_setting("dictation", {"connection": "audio-box", "model": "gemini-3.8-flash"})
    res_chat = dictation.transcribe_base64(encoded)
    assert res_chat["mode"] == "chat" and res_chat["text"] == "fix the failing test in server.py"
    chat_call = next(c for c in reversed(fake_stt_provider.calls) if c["method"] == "POST")
    assert chat_call["path"] == "/v1/chat/completions"
    body = json.loads(chat_call["raw"].decode("utf-8"))
    assert body["model"] == "gemini-3.8-flash"
    parts = body["messages"][-1]["content"]
    assert any(p.get("type") == "input_audio" and p["input_audio"]["format"] == "wav" for p in parts)


def test_settings_validation_rejects_bad_dictation_values():
    assert dictation.validate(None) is None
    assert dictation.validate({"enabled": False}) == {"enabled": False}
    assert dictation.validate({"connection": "audio-box", "model": "my-whisper"}) == {
        "connection": "audio-box", "model": "my-whisper",
    }
    for invalid in ("off", {"connection": "audio-box", "model": "bad\nmodel"}, {"unknown": 1}):
        with pytest.raises(ValueError):
            dictation.validate(invalid)


def test_browser_voice_bar_settings_picker_and_cursor_insertion(page, fake_stt_provider):
    freehand_ui._models_seen.clear()
    saved = connections.mutate({
        "operation": "save", "name": "Studio Audio", "key": "test-only-browser-dictation", "default": True,
        "config": {"provider": "openai-chat", "api_base": fake_stt_provider.api_base,
                   "auth": "api_key", "model": "gpt-5.6-sol"},
    })
    cid = saved["id"]
    page.eval("loadOverview()")
    page.wait_for("!$('dictate').hidden")

    page.eval("void openSettings('defaults')")
    page.wait_for("Boolean(document.querySelector('#dialog .dictation-scope select'))")
    page.wait_for(
        "Array.from(document.querySelectorAll('#dialog .dictation-scope select option'))"
        ".some(o => o.value.includes('whisper-large-v3-turbo'))"
    )
    opt_values = page.eval(
        "Array.from(document.querySelectorAll('#dialog .dictation-scope select option')).map(o => o.value)"
    )
    assert f"model:{cid}:gpt-4o-mini-transcribe" in opt_values
    assert f"model:{cid}:whisper-large-v3-turbo" in opt_values
    assert not any("gpt-5.6-sol" in v or "gpt-realtime-2" in v for v in opt_values)

    page.eval(
        "(() => { const sel = document.querySelector('#dialog .dictation-scope select');"
        f"sel.value = 'custom:{cid}'; sel.dispatchEvent(new Event('change', {{bubbles:true}})); }})()"
    )
    page.wait_for("Boolean(document.querySelector('#dialog .dictation-custom-input'))")
    page.eval(
        "(() => { const inp = document.querySelector('#dialog .dictation-custom-input');"
        "inp.value = 'faster-whisper-small'; inp.dispatchEvent(new Event('input', {bubbles:true}));"
        "inp.dispatchEvent(new Event('change', {bubbles:true})); })()"
    )
    page.wait_for("document.querySelector('#toasts')?.textContent.includes('Transcription model saved')")
    assert session.read_settings().get("dictation") == {"connection": cid, "model": "faster-whisper-small"}

    ui.click(page, "#dialog .dictation-setting .switch")
    page.wait_for("$('dictate').hidden === true && !document.querySelector('#dialog .dictation-scope')")
    ui.click(page, "#dialog .dictation-setting .switch")
    page.wait_for("$('dictate').hidden === false && Boolean(document.querySelector('#dialog .dictation-scope select'))")
    page.eval(
        "(() => { const sel = document.querySelector('#dialog .dictation-scope select');"
        f"sel.value = 'model:{cid}:whisper-large-v3-turbo';"
        "sel.dispatchEvent(new Event('change', {bubbles:true})); })()"
    )
    ui.key(page, "Escape")
    page.wait_for("!$('dialog').open")

    _install_synth_mic(page, gain=0.35)
    page.eval("window.__sentTexts = []; window.__origSend = send; "
              "send = async () => { __sentTexts.push($('input').value); };")
    try:
        page.eval("setInput('Please !'); $('input').setSelectionRange(7, 7); grow();")
        ui.click(page, "#dictate")
        page.wait_for("!$('voice-bar').hidden && $('composer').classList.contains('is-dictating')")
        page.eval("new Promise(r => setTimeout(r, 220))")
        assert page.eval("$('voice-wave').width") > 0
        ui.click(page, "#voice-cancel")
        page.wait_for("$('voice-bar').hidden && !$('composer').classList.contains('is-dictating')")
        assert page.eval("$('input').value") == "Please !" and page.eval("window.__sentTexts.length") == 0

        page.eval("$('input').focus(); $('input').setSelectionRange(7, 7);")
        ui.click(page, "#dictate")
        page.wait_for("!$('voice-bar').hidden && $('composer').classList.contains('is-dictating')")
        page.eval("new Promise(r => setTimeout(r, 650))")
        ui.click(page, "#voice-stop")
        page.wait_for("$('voice-bar').hidden && $('input').value.includes('server.py')")
        assert page.eval("$('input').value") == "Please fix the failing test in server.py !"
        assert page.eval("window.__sentTexts.length") == 0

        page.eval("setInput(''); grow();")
        ui.click(page, "#dictate")
        page.wait_for("!$('voice-bar').hidden")
        page.eval("new Promise(r => setTimeout(r, 650))")
        ui.click(page, "#voice-send")
        page.wait_for("$('voice-bar').hidden && window.__sentTexts.length === 1")
        assert page.eval("window.__sentTexts[0]") == "fix the failing test in server.py"
    finally:
        page.eval("send = window.__origSend")

    page.set_viewport(390, 844)
    page.eval("void openSettings('defaults')")
    page.wait_for("Boolean(document.querySelector('#dialog .dictation-scope select'))")
    mobile_box = page.eval("""(() => {
      const topWhat = document.querySelector('#dialog .dictation-setting .what').getBoundingClientRect();
      const scope = document.querySelector('#dialog .dictation-scope').getBoundingClientRect();
      const scopeWhat = document.querySelector('#dialog .dictation-scope .what').getBoundingClientRect();
      const sel = document.querySelector('#dialog .dictation-scope select').getBoundingClientRect();
      const micW = document.querySelector('#dialog .dictation-mic-scope select').getBoundingClientRect().width;
      return { topWhatW: topWhat.width, stacked: sel.top >= scopeWhat.bottom - 2,
               selW: sel.width, micW, fits: sel.right <= scope.right + 1 };
    })()""")
    assert mobile_box["topWhatW"] >= 220 and mobile_box["stacked"] is True
    assert abs(mobile_box["selW"] - mobile_box["micW"]) < 1 and mobile_box["fits"] is True


def test_browser_microphone_selector_quiet_mic_and_dead_input_notice(page, fake_stt_provider):
    freehand_ui._models_seen.clear()
    connections.mutate({
        "operation": "save", "name": "Audio Service", "key": "test-only-mic-key", "default": True,
        "config": {"provider": "openai-chat", "api_base": fake_stt_provider.api_base,
                   "auth": "api_key", "model": "gpt-5.6-sol"},
    })
    page.eval("loadOverview()")
    page.wait_for("!$('dictate').hidden")

    _install_synth_mic(page, gain=0.006, label="Primary Microphone")
    page.eval("""
      navigator.mediaDevices.enumerateDevices = async () => [
        { kind: "audioinput", deviceId: "mic-a", label: "Primary Microphone" },
        { kind: "audioinput", deviceId: "mic-b", label: "Secondary Microphone" },
      ];
    """)

    ui.click(page, "#dictate")
    page.wait_for("!$('voice-bar').hidden")
    assert page.eval("window.__lastConstraints?.audio?.deviceId") is None
    ui.click(page, "#voice-cancel")
    page.wait_for("$('voice-bar').hidden")

    page.eval("void openSettings('defaults')")
    page.wait_for(
        "Array.from(document.querySelectorAll('#dialog .dictation-mic-scope select option'))"
        ".some(o => o.value === 'mic-b')"
    )
    page.eval(
        "(() => { const sel = document.querySelector('#dialog .dictation-mic-scope select');"
        "sel.value = 'mic-b'; sel.dispatchEvent(new Event('change', {bubbles:true})); })()"
    )
    ui.key(page, "Escape")
    page.wait_for("!$('dialog').open")

    page.eval("setInput(''); grow(); window.__micLabel = 'Secondary Microphone';")
    ui.click(page, "#dictate")
    page.wait_for("!$('voice-bar').hidden && $('composer').classList.contains('is-dictating')")
    assert page.eval("window.__lastConstraints?.audio?.deviceId?.exact") == "mic-b"
    page.eval("new Promise(r => setTimeout(r, 650))")
    ui.click(page, "#voice-stop")
    page.wait_for("$('voice-bar').hidden && $('input').value.includes('server.py')")

    page.eval("setInput(''); grow(); window.__micGain = 0; window.__micLabel = 'Muted Input';")
    ui.click(page, "#dictate")
    page.wait_for("!$('voice-bar').hidden")
    page.eval("new Promise(r => setTimeout(r, 450))")
    ui.click(page, "#voice-stop")
    page.wait_for(
        "$('voice-bar').hidden && document.querySelector('#toasts')?.textContent.includes('Muted Input')"
    )


def test_endpoint_404_automatically_falls_back_and_caches_winning_route(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    monkeypatch.setenv("CUSTOM_AUDIO_KEY", "test-only-fallback-credential")
    dictation._route_cache.clear()
    prov = _FakeAudioProvider(["gemini-3.5-transcribe"], transcript="fallback succeeded")
    orig_post = prov.server.RequestHandlerClass.do_POST

    def chat_only_post(self: Any) -> None:
        if self.path.endswith("/audio/transcriptions"):
            self.rfile.read(int(self.headers.get("Content-Length") or "0"))
            prov.calls.append({"method": "POST", "path": self.path})
            self.send_response(404)
            self.end_headers()
            return
        orig_post(self)

    prov.server.RequestHandlerClass.do_POST = chat_only_post  # type: ignore[method-assign]
    try:
        session.write_settings({
            "provider": "openai-chat", "api_base": prov.api_base, "auth": "api_key",
            "api_key_env": "CUSTOM_AUDIO_KEY", "model": "gemini-3.5-transcribe",
            "dictation": {"connection": "current", "model": "gemini-3.5-transcribe"},
        })
        encoded = base64.b64encode(_make_wav(0.45)).decode("ascii")
        first = dictation.transcribe_base64(encoded)
        assert first["text"] == "fallback succeeded" and first["mode"] == "chat"
        assert [c["path"] for c in prov.calls] == ["/v1/audio/transcriptions", "/v1/chat/completions"]

        # Second call uses the cached route directly without hitting 404 again.
        prov.calls.clear()
        second = dictation.transcribe_base64(encoded)
        assert second["text"] == "fallback succeeded" and [c["path"] for c in prov.calls] == ["/v1/chat/completions"]
    finally:
        dictation._route_cache.clear()
        prov.close()
