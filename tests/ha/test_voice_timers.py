"""Countdowns on the satellite, through Home Assistant's own timer intents.

The household's house has no exposed `timer` helper, so before this every
"תפעיל טיימר לחמש דקות" had nothing to run on. A satellite that keeps timers
(the Voice PE does) is what Home Assistant's own agent uses.
"""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.components.intent import async_register_timer_handler
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.needle_assist.executor import CallExecutor


@pytest.fixture
async def satellite(hass: HomeAssistant) -> tuple[str, list[Any]]:
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "intent", {})
    entry = MockConfigEntry(domain="test")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("test", "voice_pe")})
    events: list[Any] = []
    async_register_timer_handler(
        hass, device.id, lambda kind, timer: events.append((kind, timer)))
    return device.id, events


async def _run(hass: HomeAssistant, device_id: str | None, action: str,
               text: str, **arguments: Any):
    return await CallExecutor(hass).execute(
        {"name": "timer_control", "arguments": {"action": action, **arguments}},
        device_id, Context(), text)


async def test_a_countdown_starts_on_the_satellite(
        hass: HomeAssistant, satellite: tuple[str, list[Any]]) -> None:
    device_id, events = satellite
    outcome = await _run(hass, device_id, "start", "תפעיל טיימר לחמש דקות",
                         minutes=5, name="pasta_timer")
    assert outcome.ok, outcome.detail
    assert outcome.speech == "טיימר ל5 דקות הופעל"
    (kind, timer), = events
    assert timer.start_minutes == 5
    # The model's invented slug is not the timer's name.
    assert not timer.name

    status = await _run(hass, device_id, "query", "כמה זמן נשאר בטיימר")
    assert status.ok and status.speech.startswith("נשארו ")

    cancel = await _run(hass, device_id, "cancel", "תבטל את הטיימר")
    assert cancel.ok and cancel.speech == "הטיימר בוטל"


async def test_no_timer_running_is_said(
        hass: HomeAssistant, satellite: tuple[str, list[Any]]) -> None:
    device_id, _ = satellite
    outcome = await _run(hass, device_id, "pause", "תעצור את הטיימר")
    assert outcome.ok and outcome.speech == "אין טיימר פעיל"
    status = await _run(hass, device_id, "query", "כמה זמן נשאר בטיימר")
    assert status.speech == "אין טיימר פעיל"


async def test_without_a_satellite_the_helpers_still_answer(
        hass: HomeAssistant, satellite: tuple[str, list[Any]]) -> None:
    """Typed in the app there is no device; the old path is unchanged."""
    outcome = await _run(hass, None, "start", "תפעיל טיימר לחמש דקות", minutes=5)
    assert not outcome.ok
