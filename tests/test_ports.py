import pytest

from application.ports import LLMClient, ModelCatalog, Verifier
from domain import GenParams, VerificationResult


def make_client(name=None):
    kwargs = {"name": name} if name else {}

    class Client(LLMClient, **kwargs):
        @classmethod
        def from_config(cls, cfg):
            return cls()

        def complete(self, messages, params):
            return "reply"

    return Client


def test_named_subclass_is_registered():
    client = make_client("ports-test-a")
    assert LLMClient.providers()["ports-test-a"] is client
    assert client.name == "ports-test-a"


def test_subclass_without_name_is_not_registered():
    before = LLMClient.providers()
    make_client()
    assert LLMClient.providers() == before


def test_duplicate_name_is_rejected_and_names_the_first_owner():
    make_client("ports-test-b")
    with pytest.raises(ValueError, match="'ports-test-b' is already registered"):
        make_client("ports-test-b")


def test_providers_returns_a_copy():
    make_client("ports-test-c")
    snapshot = LLMClient.providers()
    snapshot.clear()
    assert "ports-test-c" in LLMClient.providers()


def test_registered_subclass_of_a_registered_class_needs_its_own_name():
    parent = make_client("ports-test-d")

    class Child(parent, name="ports-test-e"):
        pass

    assert LLMClient.providers()["ports-test-e"] is Child
    assert LLMClient.providers()["ports-test-d"] is parent


def test_catalog_defaults_to_none():
    assert make_client()().catalog() is None


def test_client_works_through_the_interface():
    client = make_client()
    assert client.from_config(None).complete([], GenParams("m")) == "reply" # type: ignore


def test_llm_client_cannot_be_instantiated():
    with pytest.raises(TypeError):
        LLMClient() # type: ignore


def test_subclass_missing_abstract_methods_cannot_be_instantiated():
    class Incomplete(LLMClient):
        pass

    with pytest.raises(TypeError):
        Incomplete() # type: ignore


def test_catalog_and_verifier_are_abstract():
    with pytest.raises(TypeError):
        ModelCatalog() # type: ignore
    with pytest.raises(TypeError):
        Verifier() # type: ignore


def test_verifier_can_be_implemented():
    class Always(Verifier):
        def verify(self, source):
            return VerificationResult(ok=True)

    assert Always().verify("x").ok
