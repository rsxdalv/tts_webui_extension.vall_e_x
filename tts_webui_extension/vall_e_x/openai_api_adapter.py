"""VALL-E X on the OpenAI API, served from the engine's own process.

Port of the legacy adapter of the OpenAI TTS API extension (services/adapters.py
``_vall_e_x_adapter``). Changes: the engine's keyword arguments are built once
(defaults first, the client's ``params`` over them), where the legacy call passed
``prompt``, ``language``, ``accent`` and ``mode`` twice and raised TypeError as soon
as a client sent one of them.

The engine's ``tts_webui_extension.vall_e_x.api.tts(text, prompt, language, accent,
mode)`` takes exactly those five arguments, so other keys in ``params`` are dropped
(an OpenAI client may send extras; they must not fail the request). The engine has no
speed control and the legacy voice list was empty: ``speed`` and ``voice`` are
ignored. A speaker prompt goes in ``params.prompt``.
"""

import os

MODEL = "vall-e-x"

_DEFAULTS = {
    "prompt": "",
    "language": "English",
    "accent": "no-accent",
    "mode": "short",
}


def build_kwargs(params) -> dict:
    """The engine's keyword arguments: defaults, then the client's own values."""
    params = params or {}
    return {key: params.get(key, default) for key, default in _DEFAULTS.items()}


def _tts_fn(model, text, voice, speed, params):
    from tts_webui_extension.vall_e_x.api import tts

    return tts(text=text, **build_kwargs(params))


def _voices_fn(model):
    return []


def register():
    """Serves VALL-E X on the tts-webui OpenAI API from this process. Does nothing unless
    tts-webui started the engine with OPENAI_PROXY_HOST set (inside the Gradio host there
    is no such server)."""
    if not os.environ.get("OPENAI_PROXY_HOST"):
        return
    try:
        from tts_webui_extension.openai_tts_api.harness import setup_oai_server

        # host is passed on purpose: older harness releases default to 0.0.0.0, which would
        # serve the model, without a key, to every device on the network.
        setup_oai_server(
            tts_fn=_tts_fn, get_voices_fn=_voices_fn, model=MODEL, host="127.0.0.1"
        )
    except Exception as e:
        print(f"Error registering the VALL-E X API adapter: {e}")
        print("VALL-E X will not be available on the OpenAI API.")
