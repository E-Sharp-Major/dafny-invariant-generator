import warnings

import pytest

from adapters.llm import ENTRY_POINT_GROUP, discover_providers
from adapters.llm.lmstudio_client import LMStudioClient
from application.ports import LLMClient
from domain import GenParams, ProviderConfig


def write_plugin(tmp_path, module, source):
    (tmp_path / f"{module}.py").write_text(source)
    dist = tmp_path / f"{module}-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(f"[{ENTRY_POINT_GROUP}]\n{module} = {module}\n")


def test_builtin_providers_are_found():
    assert discover_providers()["lmstudio"] is LMStudioClient


def test_discovery_is_repeatable():
    first = discover_providers()
    assert discover_providers() == first


def test_result_matches_the_registry():
    assert discover_providers() == LLMClient.providers()


def test_entry_point_plugin_is_discovered(tmp_path, monkeypatch):
    write_plugin(
        tmp_path, "plugin_ok",
        "from application.ports import LLMClient\n"
        "class Fake(LLMClient, name='plugin-ok'):\n"
        "    @classmethod\n"
        "    def from_config(cls, cfg): return cls()\n"
        "    def complete(self, messages, params): return 'ok'\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    providers = discover_providers()
    assert {"plugin-ok", "lmstudio"} <= set(providers)
    assert providers["plugin-ok"].from_config(ProviderConfig()).complete([], GenParams("m")) == "ok"


def test_broken_plugin_is_skipped_with_a_warning(tmp_path, monkeypatch):
    write_plugin(tmp_path, "plugin_broken", "raise RuntimeError('boom')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.warns(UserWarning, match="skipping LLM plugin 'plugin_broken'.*boom"):
        assert "lmstudio" in discover_providers()


def test_no_warning_without_plugins():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        discover_providers()
