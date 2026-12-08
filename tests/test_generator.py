import pytest

from application.generator import InvariantGenerator, parse_invariants
from application.ports import LLMClient
from domain import Completion, GenParams, LLMUnavailableError, Usage

MARK = "// @AI : Generate Invariant"
SOURCE = f"method M()\n{{\n  {MARK}\n  while i < n\n  {{\n  }}\n}}\n"


class ScriptedClient(LLMClient, name="scripted-generator-test"):
    def __init__(self, reply="invariant 0 <= i"):
        self.reply = reply
        self.usage = Usage()
        self.finish_reason = None
        self.calls = []

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def complete(self, messages, params):
        self.calls.append((list(messages), params))
        if isinstance(self.reply, Exception):
            raise self.reply
        return Completion(self.reply, self.usage, self.finish_reason)


def test_plain_lines():
    assert parse_invariants("invariant 0 <= i <= n\ninvariant r in a[..]") == [
        "invariant 0 <= i <= n",
        "invariant r in a[..]",
    ]


def test_empty_and_whitespace_replies():
    assert parse_invariants("") == []
    assert parse_invariants("  \n\n  ") == []


def test_reply_without_invariants_gives_nothing():
    assert parse_invariants("I think the loop computes the minimum.") == []


def test_fenced_block_with_language_tag():
    assert parse_invariants("```dafny\ninvariant 0 <= i\n```") == ["invariant 0 <= i"]


def test_prose_around_a_fenced_block_is_ignored():
    reply = "Here you go:\n```\ninvariant a\n```\nThis holds because invariant b is wrong"
    assert parse_invariants(reply) == ["invariant a"]


def test_when_a_fenced_block_exists_only_its_content_is_used():
    reply = "invariant fake is mentioned first\n```\ninvariant real\n```\ninvariant fake2 too"
    assert parse_invariants(reply) == ["invariant real"]


def test_text_in_several_fenced_blocks_is_combined():
    reply = "```\ninvariant a\n```\nmore\n```dafny\ninvariant b\n```"
    assert parse_invariants(reply) == ["invariant a", "invariant b"]


def test_unterminated_fence_is_tolerated():
    assert parse_invariants("```dafny\ninvariant a\ninvariant b") == ["invariant a", "invariant b"]


def test_prose_before_and_after_plain_invariants():
    reply = "The invariants are:\ninvariant a\ninvariant b\nThese ensure the postcondition."
    assert parse_invariants(reply) == ["invariant a", "invariant b"]


@pytest.mark.parametrize(
    "line", ["- invariant x", "* invariant x", "1. invariant x", "2) invariant x", "• invariant x"]
)
def test_bullets_and_numbering_are_removed(line):
    assert parse_invariants(line) == ["invariant x"]


def test_backticks_are_removed():
    assert parse_invariants("`invariant x`\n```invariant y```") == ["invariant x", "invariant y"]


def test_keyword_is_normalised_to_lowercase():
    assert parse_invariants("Invariant x\nINVARIANT y") == ["invariant x", "invariant y"]


def test_free_invariant_becomes_a_checked_invariant():
    assert parse_invariants("free invariant false") == ["invariant false"]


def test_trailing_semicolon_is_removed():
    assert parse_invariants("invariant x;\ninvariant y ;") == ["invariant x", "invariant y"]


def test_duplicates_are_removed_keeping_the_first_position():
    reply = "invariant a\ninvariant b\ninvariant  a\ninvariant b;"
    assert parse_invariants(reply) == ["invariant a", "invariant b"]


def test_order_is_preserved():
    reply = "invariant 0 <= i <= n\ninvariant forall k :: 0 <= k < i ==> a[k] > 0"
    assert parse_invariants(reply) == reply.split("\n")


def test_continuation_after_a_trailing_operator():
    reply = "invariant forall k :: 0 <= k < i ==>\n    r <= a[k]\ninvariant b"
    assert parse_invariants(reply) == ["invariant forall k :: 0 <= k < i ==>\nr <= a[k]", "invariant b"]


def test_continuation_before_a_leading_operator():
    reply = "invariant forall k :: 0 <= k < i\n    ==> r <= a[k]\ninvariant b"
    assert parse_invariants(reply) == ["invariant forall k :: 0 <= k < i\n==> r <= a[k]", "invariant b"]


def test_continuation_inside_open_brackets():
    reply = "invariant f(a,\n    b)\ninvariant c"
    assert parse_invariants(reply) == ["invariant f(a,\nb)", "invariant c"]


def test_prose_after_a_complete_clause_is_not_a_continuation():
    reply = "invariant 0 <= i\nThis keeps i in range\ninvariant b"
    assert parse_invariants(reply) == ["invariant 0 <= i", "invariant b"]


def test_closing_bracket_line_without_an_open_bracket_is_not_a_continuation():
    assert parse_invariants("invariant a\n}\n)\ninvariant b") == ["invariant a", "invariant b"]


def test_closing_bracket_line_closes_an_open_bracket():
    assert parse_invariants("invariant f(a,\n  b\n)\ninvariant c") == ["invariant f(a,\nb\n)", "invariant c"]


def test_trailing_comment_does_not_trigger_a_continuation():
    reply = "invariant x // note =\nand then prose\ninvariant y"
    assert parse_invariants(reply) == ["invariant x", "invariant y"]


def test_code_lines_are_dropped():
    reply = "invariant a\nwhile i < n\n{\n  i := i + 1;\n}\ndecreases n - i"
    assert parse_invariants(reply) == ["invariant a"]


def test_think_block_is_removed():
    reply = "<think>maybe invariant fake</think>\ninvariant real"
    assert parse_invariants(reply) == ["invariant real"]


def test_multiline_think_block_is_removed():
    reply = "<think>\ninvariant fake1\ninvariant fake2\n</think>\ninvariant real"
    assert parse_invariants(reply) == ["invariant real"]


def test_unfinished_think_block_yields_nothing():
    assert parse_invariants("<think>still thinking invariant fake") == []


def test_windows_line_endings_in_the_reply():
    assert parse_invariants("invariant a\r\ninvariant b\r\n") == ["invariant a", "invariant b"]


def test_empty_invariant_keyword_is_ignored():
    assert parse_invariants("invariant\ninvariant b") == ["invariant b"]


def test_non_ascii_text_survives():
    assert parse_invariants("invariant s == \"мінімум\"") == ['invariant s == "мінімум"']


def test_generate_sends_the_prompt_and_parameters_and_parses_the_reply():
    params = GenParams("m1", temperature=0.6, max_tokens=100, ttl=30)
    client = ScriptedClient("```\ninvariant 0 <= i\n```")
    result = InvariantGenerator(client, params).generate(SOURCE, 0)
    assert result.invariants == ["invariant 0 <= i"]
    (messages, sent_params), = client.calls
    assert sent_params == params
    assert messages[0].role == "system" and "THIS LOOP" in messages[1].content
    assert "while i < n" in messages[1].content


def test_repair_sends_the_errors_and_the_current_program():
    client = ScriptedClient("invariant 0 <= i <= n\ninvariant b")
    generator = InvariantGenerator(client, GenParams("m1"))
    candidate = SOURCE.replace("while i < n\n", "while i < n\n    invariant CURRENT\n")
    result = generator.repair(candidate, 0, ["program.dfy(4,5): Error: index out of range"])
    assert result.invariants == ["invariant 0 <= i <= n", "invariant b"]
    prompt = client.calls[0][0][1].content
    assert "CURRENT" in prompt and "index out of range" in prompt


def test_generate_propagates_client_errors():
    client = ScriptedClient(LLMUnavailableError("server went away"))
    with pytest.raises(LLMUnavailableError):
        InvariantGenerator(client, GenParams("m")).generate(SOURCE, 0)


def test_generate_returns_an_empty_list_when_nothing_usable_comes_back():
    client = ScriptedClient("I cannot help with that")
    assert InvariantGenerator(client, GenParams("m")).generate(SOURCE, 0).invariants == []


def test_bad_loop_index_does_not_call_the_model():
    client = ScriptedClient()
    with pytest.raises(IndexError):
        InvariantGenerator(client, GenParams("m")).generate(SOURCE, 3)
    assert client.calls == []


def test_generate_passes_baseline_errors_to_the_prompt():
    client = ScriptedClient()
    InvariantGenerator(client, GenParams(model="m")).generate(SOURCE, 0, ["program.dfy(1,1): Error: boom"])
    assert "program.dfy(1,1): Error: boom" in client.calls[0][0][1].content


def test_comment_lines_are_not_continuations():
    reply = (
        "invariant r == a[0]\n"
        "invariant forall k :: 0 <= k < i ==> r <= a[k]\n"
        "// @AI : Generate Invariant\n"
        "invariant 0 <= i"
    )
    assert parse_invariants(reply) == [
        "invariant r == a[0]",
        "invariant forall k :: 0 <= k < i ==> r <= a[k]",
        "invariant 0 <= i",
    ]


def test_comments_never_reach_a_clause():
    reply = "invariant a // why\n/* block */ invariant b\n  // only a comment\n"
    assert parse_invariants(reply) == ["invariant a", "invariant b"]


def test_a_comment_after_an_open_bracket_still_allows_the_continuation():
    reply = "invariant f( // args\n  b)\ninvariant c"
    assert parse_invariants(reply) == ["invariant f(\nb)", "invariant c"]


def test_repair_passes_rejected_invariants_to_the_prompt():
    client = ScriptedClient()
    InvariantGenerator(client, GenParams(model="m")).repair(
        SOURCE, 0, ["e"], rejected=["invariant min <= r  [mentions forbidden `min`]"]
    )
    assert "invariant min <= r  [mentions forbidden `min`]" in client.calls[0][0][1].content


def test_generation_carries_the_usage_and_finish_reason_of_the_request():
    client = ScriptedClient("invariant a")
    client.usage = Usage(10, 20, 5)
    client.finish_reason = "length"
    generation = InvariantGenerator(client, GenParams("m")).generate(SOURCE, 0)
    assert generation.usage == Usage(10, 20, 5) and generation.finish_reason == "length"


def test_repair_carries_the_usage_too():
    client = ScriptedClient("invariant a")
    client.usage = Usage(1, 2)
    generation = InvariantGenerator(client, GenParams("m")).repair(SOURCE, 0, ["program.dfy(1,1): Error: x"])
    assert generation.usage == Usage(1, 2) and generation.finish_reason is None
