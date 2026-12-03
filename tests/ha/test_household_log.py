"""Sentences from the household's own utterance log, end to end.

Each one was answered wrongly by v1.11.1 on the household's Home Assistant.
The model's answer is patched in as the shipped v11 adapter actually gave it
(`artifacts/tape_v11_real.jsonl`), so what is tested is the layer around it:
"מה הטמפרטורה בסלון" came back from the model as a question about the lights,
and the household heard "לא, מזגן סלון".
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er

AGENT = "conversation.needle_assist"


def _answer(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"function_calls": list(calls), "confidence": 0.0,
            "success": True, "error": None}


@pytest.fixture
def house(hass: HomeAssistant) -> dict[str, str]:
    """The household's rooms, with the readings its own registry carries."""
    areas = ar.async_get(hass)
    entities = er.async_get(hass)
    made: dict[str, str] = {}
    for domain, unique, room, state, attributes in (
        ("sensor", "living_temp", "סלון", "26.2",
         {"friendly_name": "חיישן טמפרטורה סלון טמפרטורה",
          "device_class": "temperature", "unit_of_measurement": "°C"}),
        ("sensor", "parents_temp", "חדר הורים", "25.8",
         {"friendly_name": "חיישן טמפרטורה חדר הורים טמפרטורה",
          "device_class": "temperature", "unit_of_measurement": "°C"}),
        # A machine's thermometer in the hall, which is not the hall's.
        ("sensor", "gas_heater_temp", "הול", "31.19",
         {"friendly_name": "חימום מים בגז טמפרטורה",
          "device_class": "temperature", "unit_of_measurement": "°C"}),
        ("climate", "living_ac", "סלון", "off",
         {"friendly_name": "מזגן סלון", "current_temperature": 27}),
        ("climate", "parents_ac", "חדר הורים", "off",
         {"friendly_name": "מזגן חדר הורים", "current_temperature": 26}),
        ("vacuum", "x50", "הול", "docked", {"friendly_name": "שואב רובוטי"}),
        ("light", "shower_lamp", "מקלחת", "off", {"friendly_name": "מנורת מקלחת"}),
    ):
        area = areas.async_get_area_by_name(room) or areas.async_create(room)
        entry = entities.async_get_or_create(
            domain, "needle_test", unique, suggested_object_id=unique)
        entities.async_update_entity(entry.entity_id, area_id=area.id)
        hass.states.async_set(entry.entity_id, state, attributes)
        async_expose_entity(hass, "conversation", entry.entity_id, True)
        made[unique] = entry.entity_id
    return made


@pytest.fixture
async def agent(hass: HomeAssistant, loaded_runner: Any,
                entry: ConfigEntry) -> ConfigEntry:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _say(hass: HomeAssistant, agent: ConfigEntry, text: str,
               *calls: dict[str, Any]) -> str:
    with patch.object(agent.runtime_data, "complete",
                      return_value=_answer(*calls)) as complete:
        result = await conversation.async_converse(
            hass, text, None, Context(), language="he", agent_id=AGENT)
    _say.complete = complete  # type: ignore[attr-defined]
    return str(result.response.speech["plain"]["speech"])


async def test_a_room_temperature_is_its_thermometer(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    said = await _say(hass, agent, "מה הטמפרטורה בסלון?",
                      {"name": "get_state",
                       "arguments": {"domain": "light", "area": "living_room"}})
    assert said == "בסלון 26.2 מעלות"


async def test_misheard_degrees_are_still_a_temperature(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """"כמה מהלות בסלון" was answered with the weather."""
    said = await _say(hass, agent, " כמה מהלות בסלון?",
                      {"name": "get_weather", "arguments": {"day_offset": 1}})
    assert said == "בסלון 26.2 מעלות"


async def test_no_room_named_reads_every_room_that_has_one(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    said = await _say(hass, agent, " מה הטמפרטורה?",
                      {"name": "get_state", "arguments": {"domain": "light"}})
    assert "בסלון 26.2 מעלות" in said
    assert "בחדר הורים 25.8 מעלות" in said
    assert "31" not in said


async def test_a_machines_thermometer_is_not_the_rooms(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    said = await _say(hass, agent, "מה הטמפרטורה בהול",
                      {"name": "get_state", "arguments": {"domain": "climate"}})
    assert "31" not in said


async def test_the_vacuum_says_where_it_is(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """"מה מצב השואב" was answered "לא, שואב רובוטי"."""
    said = await _say(hass, agent, "מה מצב השואב?",
                      {"name": "get_state",
                       "arguments": {"domain": "cover", "state": "on"}})
    assert said == "שואב רובוטי כרגע בתחנת עגינה"


async def test_is_it_off_of_something_off_is_yes(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    said = await _say(hass, agent, "האם האור במקלחת כבוי?",
                      {"name": "get_state", "arguments": {"domain": "light"}})
    assert said == "כן"
    said = await _say(hass, agent, "האם האור במקלחת דלוק?",
                      {"name": "get_state", "arguments": {"domain": "cover"}})
    assert said == "לא, כבוי"


async def test_the_clock_with_a_question_mark(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """Refused four times in the log."""
    said = await _say(hass, agent, "מה השעה?",
                      {"name": "get_datetime", "arguments": {"action": "time"}})
    assert said.startswith("השעה ")


@pytest.mark.parametrize("text, reply", [
    (" תודה.", "בשמחה"), ("בוקר טוב.", "בוקר טוב"),
])
async def test_thanks_and_greetings_are_answered_without_the_model(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry,
        text: str, reply: str) -> None:
    said = await _say(hass, agent, text)
    assert said == reply
    _say.complete.assert_not_called()  # type: ignore[attr-defined]


async def test_nothing_of_that_kind_exposed_is_not_a_room_question(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """The household took its vacuum out of Assist; "באיזה חדר" loops."""
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity as expose,
    )
    expose(hass, "conversation", house["x50"], False)
    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "get_state", "arguments": {"domain": "cover"}})):
        result = await conversation.async_converse(
            hass, "מה מצב השואב?", None, Context(), language="he",
            agent_id=AGENT)
    assert result.response.speech["plain"]["speech"] == "לא מצאתי מכשיר מתאים"
    assert not result.continue_conversation


async def test_two_new_conversations_do_not_share_a_follow_up(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """A "באיזה חדר" asked in one conversation is not answered by another."""
    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "light_control", "arguments": {"action": "on"}})) as complete:
        first = await conversation.async_converse(
            hass, "תדליק את המנורה הגדולה", None, Context(), language="he",
            agent_id=AGENT)
        await conversation.async_converse(
            hass, "במקלחת", None, Context(), language="he", agent_id=AGENT)
    assert first.conversation_id
    # The second sentence was not joined onto the first.
    assert all("המנורה הגדולה" not in str(call.args[0])
               for call in complete.call_args_list[1:])


async def test_humidity_outside_is_the_number(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    hass.states.async_set("weather.home", "cloudy",
                          {"friendly_name": "בית", "temperature": 22,
                           "humidity": 92})
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity as expose,
    )
    expose(hass, "conversation", "weather.home", True)
    said = await _say(hass, agent, "מה הלחות בחוץ?",
                      {"name": "get_weather", "arguments": {}})
    assert said == "הלחות בחוץ 92 אחוז"


async def test_an_air_conditioner_on_a_plug_is_switched(
        hass: HomeAssistant, house: dict[str, str]) -> None:
    """"תדליק את המזגן בחדר ילדים" - the household's kids' room AC is a
    switch, and the lamp's plug beside it must not move."""
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity as expose,
    )
    from pytest_homeassistant_custom_component.common import async_mock_service

    from custom_components.needle_assist.executor import CallExecutor

    areas = ar.async_get(hass)
    kids = areas.async_create("חדר ילדים")
    entities = er.async_get(hass)
    made = {}
    for unique, name in (("kids_ac", "מזגן חדר ילדים"),
                         ("kids_lamp_plug", "שקע מנורה חדר ילדים")):
        entry = entities.async_get_or_create(
            "switch", "needle_test", unique, suggested_object_id=unique)
        entities.async_update_entity(entry.entity_id, area_id=kids.id)
        hass.states.async_set(entry.entity_id, "off", {"friendly_name": name})
        expose(hass, "conversation", entry.entity_id, True)
        made[unique] = entry.entity_id
    calls = async_mock_service(hass, "switch", "turn_on")
    outcome = await CallExecutor(hass).execute(
        {"name": "climate_control", "arguments": {"action": "run"}},
        None, Context(), "תדליק את המזגן בחדר ילדים")
    assert outcome.ok, outcome.detail
    assert [c.data["entity_id"] for c in calls] == [[made["kids_ac"]]]


async def test_the_plugged_air_conditioner_answers_a_state_question(
        hass: HomeAssistant, house: dict[str, str]) -> None:
    from homeassistant.components.homeassistant.exposed_entities import (
        async_expose_entity as expose,
    )

    from custom_components.needle_assist.executor import CallExecutor

    kids = ar.async_get(hass).async_create("חדר ילדים")
    entry = er.async_get(hass).async_get_or_create(
        "switch", "needle_test", "kids_ac2", suggested_object_id="kids_ac2")
    er.async_get(hass).async_update_entity(entry.entity_id, area_id=kids.id)
    hass.states.async_set(entry.entity_id, "on", {"friendly_name": "מזגן חדר ילדים"})
    expose(hass, "conversation", entry.entity_id, True)
    outcome = await CallExecutor(hass).execute(
        {"name": "get_state", "arguments": {"domain": "climate"}},
        None, Context(), "מה המצב של המזגן בחדר ילדים")
    assert outcome.speech == "מזגן חדר ילדים כרגע מופעל"


async def test_a_bare_device_name_asks_which_way(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """"מזגן חדר הורים" - three times in the log, and switched off each time.

    Asked instead, and the answer runs on the same conversation.
    """
    from pytest_homeassistant_custom_component.common import async_mock_service

    on = async_mock_service(hass, "climate", "turn_on")
    off = async_mock_service(hass, "climate", "turn_off")
    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "climate_control", "arguments": {"action": "off"}})):
        asked = await conversation.async_converse(
            hass, "מזגן חדר הורים", None, Context(), language="he",
            agent_id=AGENT)
    assert asked.response.speech["plain"]["speech"] == "להדליק או לכבות?"
    assert asked.continue_conversation
    assert not on and not off

    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "climate_control", "arguments": {"action": "run"}})
            ) as complete:
        await conversation.async_converse(
            hass, "להדליק", asked.conversation_id, Context(), language="he",
            agent_id=AGENT)
    assert complete.call_args.args[0] == "להדליק מזגן חדר הורים"
    assert [c.data["entity_id"] for c in on] == [[house["parents_ac"]]]
    assert not off


@pytest.mark.parametrize("text, call", [
    ("תכבה את המזגן בחדר הורים",
     {"name": "climate_control", "arguments": {"action": "off"}}),
    ("מזגן חדר הורים על 24",
     {"name": "climate_control", "arguments": {"action": "temp",
                                               "temperature": 24}}),
])
async def test_a_verb_or_a_value_is_not_asked_about(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry,
        text: str, call: dict[str, Any]) -> None:
    from pytest_homeassistant_custom_component.common import async_mock_service

    for service in ("turn_off", "set_temperature"):
        async_mock_service(hass, "climate", service)
    said = await _say(hass, agent, text, call)
    assert "?" not in said


@pytest.mark.parametrize("text, call, question", [
    ("האור בסלון", {"name": "light_control", "arguments": {"action": "flip"}},
     "להדליק או לכבות?"),
    ("המוזיקה", {"name": "media_control", "arguments": {"action": "pause"}},
     "לנגן או לעצור?"),
])
async def test_every_two_way_device_is_asked(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry,
        text: str, call: dict[str, Any], question: str) -> None:
    assert await _say(hass, agent, text, call) == question


async def test_a_new_sentence_drops_the_question(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """Asked which way and answered with something else: it stands alone."""
    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "climate_control", "arguments": {"action": "off"}})):
        asked = await conversation.async_converse(
            hass, "מזגן חדר הורים", None, Context(), language="he",
            agent_id=AGENT)
    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "get_weather", "arguments": {}})) as complete:
        await conversation.async_converse(
            hass, "מה מזג האוויר", asked.conversation_id, Context(),
            language="he", agent_id=AGENT)
    assert complete.call_args.args[0] == "מה מזג האוויר"


async def test_the_reply_is_written_into_the_chat_log(
        hass: HomeAssistant, house: dict[str, str], agent: ConfigEntry) -> None:
    """As Home Assistant's own agent does: the log is the history."""
    from homeassistant.components.conversation.chat_log import (
        AssistantContent,
        async_get_chat_log,
    )
    from homeassistant.helpers import chat_session

    with patch.object(agent.runtime_data, "complete", return_value=_answer(
            {"name": "climate_control", "arguments": {"action": "off"}})):
        asked = await conversation.async_converse(
            hass, "מזגן חדר הורים", None, Context(), language="he",
            agent_id=AGENT)
    with (chat_session.async_get_chat_session(
            hass, asked.conversation_id) as session,
          async_get_chat_log(hass, session) as chat_log):
        said = [c.content for c in chat_log.content
                if isinstance(c, AssistantContent)]
    assert said == ["להדליק או לכבות?"]
