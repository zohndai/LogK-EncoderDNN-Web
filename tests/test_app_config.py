# -*- coding: utf-8 -*-
import importlib
import sys
import types


def _install_streamlit_stub(secrets):
    streamlit = types.ModuleType("streamlit")
    streamlit.secrets = secrets
    streamlit.set_page_config = lambda **kwargs: None
    components = types.ModuleType("streamlit.components")
    components_v1 = types.ModuleType("streamlit.components.v1")
    streamlit.components = components
    components.v1 = components_v1
    sys.modules["streamlit"] = streamlit
    sys.modules["streamlit.components"] = components
    sys.modules["streamlit.components.v1"] = components_v1


def test_private_hf_secrets_are_read_without_exposing_token(monkeypatch):
    _install_streamlit_stub({
        "HF_REPO_ID": "research/private-logk",
        "HF_TOKEN": "hf_read_token_value",
        "HF_REVISION": "abc123",
    })
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    settings = app._hf_settings()
    assert settings == {
        "repo_id": "research/private-logk",
        "token": "hf_read_token_value",
        "revision": "abc123",
    }
    missing, source, status = app._model_source_status()
    assert missing == []
    assert source == "huggingface"
    assert status["repo_id"] == "research/private-logk"
