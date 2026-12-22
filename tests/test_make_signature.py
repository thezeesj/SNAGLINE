# Copyright 2026 SNAGLINE contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for ``make_signature`` (issue #1104)."""

from __future__ import annotations

from snagline.events import make_signature


def test_make_signature_handles_bytes_and_bytearray_parts() -> None:
    sig1 = make_signature(b"tool_call", b"bash", b"ls")
    sig2 = make_signature(b"tool_call", b"bash", b"ls")
    sig3 = make_signature(bytearray(b"tool_call"), bytearray(b"bash"), bytearray(b"ls"))
    assert len(sig1) == 64
    assert sig1 == sig2 == sig3


def test_make_signature_bytes_do_not_collide_with_str() -> None:
    sig_bytes = make_signature("tool_call", b"bash", b"ls")
    sig_str = make_signature("tool_call", "bash", "ls")
    assert sig_bytes != sig_str


def test_make_signature_handles_non_utf8_bytes() -> None:
    sig = make_signature("tool_call", b"\xff\xfe", b"\x80\x81")
    assert len(sig) == 64
