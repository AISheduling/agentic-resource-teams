"""Typed interfaces at the mutable pipeline and JSON exchange boundaries."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Protocol, TypedDict

from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record


class MutableModule(Protocol):
    """Runtime modules gain transformation hooks during pipeline assembly.

    A dynamically installed hook cannot be enumerated as a fixed module
    attribute. Restrict this dynamic interface to assembly/installation
    boundaries; ordinary rows and callbacks use the explicit contracts below.
    """

    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: object) -> None: ...


type RuntimeNamespace = MutableModule | SimpleNamespace


class PromptRequest(Protocol):
    """A journaled request may return no reply when an attempt is incomplete."""

    def __call__(
        self,
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None: ...


type RelationProposal = tuple[str, Record, Record, int | None, Record | None]


class GatewayTransport(Sender, Protocol):
    interval: float
    end_at: datetime | None

    @property
    def timeout(self) -> float: ...

    @property
    def enable_thinking(self) -> bool | None: ...

    last_started: float | None


class GatewayFactory(Protocol):
    def __call__(
        self,
        interval: float = 0.25,
        timeout: float = 120,
        end_at: datetime | None = None,
        enable_thinking: bool | None = False,
    ) -> GatewayTransport: ...


class BudgetTransport(Sender, Protocol):
    gateway: GatewayTransport
    used: int
    limit: int


class EdgeOptions(TypedDict, total=False):
    grade: int | None
    count: int | None
    cond: str | None
    variant: str | None
    mention: str | None
