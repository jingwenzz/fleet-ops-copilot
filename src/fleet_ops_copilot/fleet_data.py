"""Simulated fleet data for the agent tools.

Every record in this module is fictional simulation data for a portfolio
project. Nothing here describes a real device, a real rollout, or a real
operations environment, and tool outputs built from it must never be
presented as real fleet state.

The data is deliberately consistent with the corpus documents, so an
agent diagnosis can combine both sources: for example gw-002 shows the
solid amber LED state that the gateway manual and the connectivity loss
guide describe, and rollout-2026-11-b has a failure rate above the ten
percent threshold the failed rollout guide uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DeviceRecord:
    device_id: str
    device_type: str
    status: str
    firmware_version: str
    last_seen: str
    battery_percent: int | None
    error_state: str | None
    detail: str

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "status": self.status,
            "firmware_version": self.firmware_version,
            "last_seen": self.last_seen,
            "battery_percent": self.battery_percent,
            "error_state": self.error_state,
            "detail": self.detail,
            "simulation": True,
        }


@dataclass
class RolloutRecord:
    rollout_id: str
    phase: str
    target_count: int
    succeeded: int
    failed: int
    pending: int
    current_step: str
    config_version: str
    error_summary: str | None

    def to_dict(self) -> dict:
        return {
            "rollout_id": self.rollout_id,
            "phase": self.phase,
            "target_count": self.target_count,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "pending": self.pending,
            "current_step": self.current_step,
            "config_version": self.config_version,
            "error_summary": self.error_summary,
            "simulation": True,
        }


DEVICES: dict[str, DeviceRecord] = {
    "gw-001": DeviceRecord(
        device_id="gw-001",
        device_type="gateway",
        status="online",
        firmware_version="2.4.1",
        last_seen="2026-11-24T21:32:00Z",
        battery_percent=None,
        error_state=None,
        detail="Solid green LED, connected to the cloud, reporting normally.",
    ),
    "gw-002": DeviceRecord(
        device_id="gw-002",
        device_type="gateway",
        status="degraded",
        firmware_version="2.4.1",
        last_seen="2026-11-24T20:47:00Z",
        battery_percent=None,
        error_state="cloud_unreachable",
        detail=(
            "Solid amber LED, online on the local link but cannot reach "
            "the cloud."
        ),
    ),
    "sensor-001": DeviceRecord(
        device_id="sensor-001",
        device_type="sensor node",
        status="active",
        firmware_version="1.8.0",
        last_seen="2026-11-24T21:28:00Z",
        battery_percent=86,
        error_state=None,
        detail="Reporting temperature and humidity every ten minutes.",
    ),
    "sensor-002": DeviceRecord(
        device_id="sensor-002",
        device_type="sensor node",
        status="low battery",
        firmware_version="1.8.0",
        last_seen="2026-11-24T21:18:00Z",
        battery_percent=14,
        error_state="low_battery",
        detail="Battery below the 20 percent low battery warning level.",
    ),
    "sensor-003": DeviceRecord(
        device_id="sensor-003",
        device_type="sensor node",
        status="unreachable",
        firmware_version="1.7.2",
        last_seen="2026-11-24T19:52:00Z",
        battery_percent=3,
        error_state="unreachable",
        detail=(
            "Gateway has not heard from this node for more than thirty "
            "minutes and its battery is nearly depleted."
        ),
    ),
}

ROLLOUTS: dict[str, RolloutRecord] = {
    "rollout-2026-11-a": RolloutRecord(
        rollout_id="rollout-2026-11-a",
        phase="canary",
        target_count=100,
        succeeded=4,
        failed=1,
        pending=95,
        current_step="canary wait",
        config_version="cfg-18",
        error_summary=None,
    ),
    "rollout-2026-11-b": RolloutRecord(
        rollout_id="rollout-2026-11-b",
        phase="failed",
        target_count=50,
        succeeded=30,
        failed=8,
        pending=12,
        current_step="expansion to fifty percent",
        config_version="cfg-19",
        error_summary=(
            "Failed devices report a configuration rejected error, and "
            "the failure rate is above ten percent of target devices."
        ),
    ),
    "rollout-2026-10-c": RolloutRecord(
        rollout_id="rollout-2026-10-c",
        phase="complete",
        target_count=80,
        succeeded=80,
        failed=0,
        pending=0,
        current_step="complete",
        config_version="cfg-17",
        error_summary=None,
    ),
}
