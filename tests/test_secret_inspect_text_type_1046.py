"""``secret_security.inspect_text`` rejects an argument that is not a string."""

# Issue #1046: an int, ``None`` or a list handed to ``inspect_text`` came back
# as ``()``, the same answer a clean string gets, so a caller passing the wrong
# object was told there was nothing to find. bytes are out of scope here: issue
# #1023 owns that contract.

from __future__ import annotations

from typing import Any

import pytest

from snagline.authorize import ToolRequest
from snagline.secret_security import as_authorize_rule, inspect_text

# The example key from the AWS docs, assembled so no key-shaped literal sits here.
KEY_ID = "AKIA" + "IOSFODNN7" + "EXAMPLE"
SECRET = f"export AWS_ACCESS_KEY_ID={KEY_ID}"


@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (123, "int"),
        (None, "NoneType"),
        (1.5, "float"),
        (True, "bool"),
        ([SECRET], "list"),
        ({"key": SECRET}, "dict"),
    ],
)
def test_non_string_text_is_rejected(value: Any, type_name: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        inspect_text(value)
    assert str(excinfo.value) == f"text must be a string; got {type_name}"


def test_the_error_does_not_echo_the_value() -> None:
    with pytest.raises(ValueError) as excinfo:
        inspect_text([SECRET])  # type: ignore[arg-type]
    assert KEY_ID not in str(excinfo.value)


def test_a_string_with_a_secret_is_still_reported() -> None:
    findings = inspect_text(SECRET)
    assert [f.rule_id for f in findings] == ["aws_access_key"]


@pytest.mark.parametrize("text", ["", "   ", "nothing to see here"])
def test_a_clean_or_empty_string_still_has_no_findings(text: str) -> None:
    assert inspect_text(text) == ()


def test_the_authorize_rule_still_skips_a_non_string_resource() -> None:
    # A hand-built request can carry anything in ``resource``. The rule must
    # keep deciding on tool_input instead of raising from inside authorization.
    rule = as_authorize_rule()

    class SecretResource:
        """Non-string resource whose str() would be a detectable secret."""

        def __str__(self) -> str:
            return SECRET

    clean = ToolRequest("Bash")
    object.__setattr__(clean, "resource", SecretResource())
    assert rule(clean) is None
    leaking = ToolRequest(
        "Bash",
        tool_input={"command": SECRET},
    )
    object.__setattr__(leaking, "resource", 123)
    verdict = rule(leaking)
    assert verdict is not None
    assert verdict.rule_id == "secret_exposure"
