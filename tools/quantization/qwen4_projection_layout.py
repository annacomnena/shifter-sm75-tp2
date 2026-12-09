"""Shared layout definition for Qwen4 mixer projection parents."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Mapping, Sequence

BF16_FORMAT = "bf16"
GROUPED_LAYOUT = "contiguous_le_v1"
PROJECTION_LAYOUT_ID = "qwen4-mixer-parents-v2"

ATTENTION_ROLES = ("query", "key", "gate", "value")
GDN_ROLES = ("query", "key", "value", "z")
GDN_CONTROL_ROLES = ("a_projection", "b_projection")
_PHYSICAL_GROUP = {"attn": "attn", "gdn": "gdn"}
_LOGICAL_GROUP = {"attn": "attention", "gdn": "gdn"}


@dataclass(frozen=True, slots=True)
class ProjectionParent:
    object_id: str
    group: str
    logical_group: str
    object_suffix: str
    roles: tuple[str, ...]
    role_rows: tuple[int, ...]
    hidden_size: int
    ranges: tuple[tuple[int, int], ...]
    component: str = "text"

    @property
    def shape(self) -> tuple[int, int]:
        return (sum(self.role_rows), self.hidden_size)

    def parameter(self, layer: int, role: str) -> str:
        return f"{self.component}/layers/{layer}/{self.logical_group}/{role}"

    def member_object(self, layer: int, role: str) -> str:
        if self.object_suffix == "qkv":
            return f"{self.component}.layers.{layer}.{self.group}.{role}"
        if self.group == "gdn" and self.object_suffix == "ab_control":
            return f"{self.component}.layers.{layer}.gdn.{role}"
        raise ValueError(f"unsupported projection suffix {self.object_suffix!r}")

    def member_objects(self, layer: int) -> tuple[str, ...]:
        return tuple(self.member_object(layer, role) for role in self.roles)

    def sliced_binding(self, role: str) -> dict:
        try:
            index = self.roles.index(role)
        except ValueError as error:
            raise ValueError(f"{role!r} is not a member of {self.object_id}") from error
        begin, end = self.ranges[index]
        return {
            "parts": [{"object": self.object_id, "range": [begin, end]}]
        }


def _make_parent(
    layer: int,
    group: str,
    logical_group: str,
    roles: Sequence[str],
    role_rows: Mapping[str, int],
    hidden_size: int,
    object_suffix: str = "qkv",
    component: str = "text",
) -> ProjectionParent:
    hidden = int(hidden_size)
    if hidden <= 0:
        raise ValueError("hidden_size must be positive")
    if set(role_rows) != set(roles):
        raise ValueError(f"{group} roles do not match row widths")
    rows = tuple(int(role_rows[role]) for role in roles)
    if any(width <= 0 for width in rows):
        raise ValueError(f"{group} projection row widths must be positive")
    ranges = []
    offset = 0
    for width in rows:
        end = offset + width * hidden
        ranges.append((offset, end))
        offset = end
    return ProjectionParent(
        object_id=f"{component}.layers.{layer}.{group}.{object_suffix}",
        group=group,
        logical_group=logical_group,
        object_suffix=object_suffix,
        roles=tuple(roles),
        role_rows=rows,
        hidden_size=hidden,
        ranges=tuple(ranges),
        component=component,
    )


def attention_parent(
    layer: int,
    *,
    query_width: int,
    key_value_width: int,
    hidden_size: int,
    component: str = "text",
) -> ProjectionParent:
    """Return the runtime-ordered Q/K/gate/V parent for an attention layer."""
    return _make_parent(
        layer,
        _PHYSICAL_GROUP["attn"],
        _LOGICAL_GROUP["attn"],
        ATTENTION_ROLES,
        {
            "query": query_width,
            "key": key_value_width,
            "gate": query_width,
            "value": key_value_width,
        },
        hidden_size,
        component=component,
    )


def gdn_parent(
    layer: int,
    *,
    key_width: int,
    value_width: int,
    hidden_size: int,
) -> ProjectionParent:
    """Return the runtime-ordered Q/K/V/Z parent for a GDN layer."""
    return _make_parent(
        layer,
        _PHYSICAL_GROUP["gdn"],
        _LOGICAL_GROUP["gdn"],
        GDN_ROLES,
        {
            "query": key_width,
            "key": key_width,
            "value": value_width,
            "z": value_width,
        },
        hidden_size,
    )


def gdn_control_parent(
    layer: int,
    *,
    control_width: int,
    hidden_size: int,
) -> ProjectionParent:
    """Return the A-then-B parent required by GDN control preparation."""
    return _make_parent(
        layer,
        _PHYSICAL_GROUP["gdn"],
        _LOGICAL_GROUP["gdn"],
        GDN_CONTROL_ROLES,
        {
            "a_projection": control_width,
            "b_projection": control_width,
        },
        hidden_size,
        object_suffix="ab_control",
    )


def parent_for_rows(
    layer: int,
    group: str,
    role_rows: Mapping[str, int],
    hidden_size: int,
    *,
    object_suffix: str = "qkv",
) -> ProjectionParent:
    """Construct a parent from measured member rows, validating the known order."""
    if group == "attn" and object_suffix == "qkv":
        roles = ATTENTION_ROLES
    elif group == "gdn" and object_suffix == "qkv":
        roles = GDN_ROLES
    elif group == "gdn" and object_suffix == "ab_control":
        roles = GDN_CONTROL_ROLES
    else:
        raise ValueError(
            f"unsupported projection group/suffix {group!r}/{object_suffix!r}"
        )
    return _make_parent(
        layer,
        group,
        _LOGICAL_GROUP[group],
        roles,
        role_rows,
        hidden_size,
        object_suffix=object_suffix,
    )


def parent_bytes(parent: ProjectionParent) -> int:
    return prod(parent.shape) * 2
