"""Translate Needle tool calls into Home Assistant service calls.

The model returns grammar-constrained JSON like::

    {"name": "light_turn_on", "arguments": {"brightness_pct": 30}}

This module turns that into ``light.turn_on`` against the right entities.

**Targeting comes from the sentence, not from the model.** In order:

1. a device named outright - "turn on the reading lamp" - matched against the
   entities this installation actually has, by friendly name or Home Assistant
   alias. A named device wins over any room, because naming one is more
   specific than naming the room it sits in.
2. a whole-home marker: "בכל הבית". Kept distinct from naming no room at all,
   because conflating them turns "turn off the light" into "turn off every
   light in the house".
3. a room named in the sentence, matched against the area registry by
   :mod:`slot_match`. With more than one call and as many rooms as calls, the
   n-th room goes to the n-th call.
4. "all the <device>" with no place named at all - every area. Checked after
   rooms, so "turn on all the lights in the kitchen" still means the kitchen.
5. a room named in the sentence that *this house does not have* - refuse.
   "Turn on the light in the garage" in a house with no garage has to fail, not
   widen to every light in the building.
6. nothing named -> the area of the device the command came from. A satellite
   in the bedroom hearing "turn on the light" means *this* room.
7. nothing named and the device is in no area -> the room this conversation
   resolved a moment ago. Only ever reached when 1-6 all found nothing, where
   the alternative is an unconstrained match over the whole house.

The model's own ``area`` slug is not consulted. It is right 51.4% of the time
against the resolver's 99.0% on the same rows, it cannot express a room outside
the twelve it was trained on, and it invents one on commands that named no room
at all - "תכבה את האור" returns ``area="terrace"`` from a live engine. See
``slot_match`` for the measurement and the reasoning.

Entity matching uses Home Assistant's own ``intent.async_match_targets`` rather
than a hand-rolled registry walk, so exposure settings, duplicate names and
device-class handling behave exactly as they do for built-in intents.

**Only what is exposed to Assist is ever a candidate.** Every path below -
named devices, rooms, scenes by slug, every timer, every satellite, every
notifier, the Music Assistant players, the weather - is filtered through
``async_should_expose`` for the conversation assistant, and nothing widens
past it when it finds nothing. Locks, scripts and timers are not exposed by
default, and a household that kept its front door away from voice has to be
able to rely on that. See :func:`slot_match.exposed`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from time import monotonic
from typing import Any

from homeassistant.components.intent import async_device_supports_timers
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
)
from homeassistant.helpers import (
    device_registry as dr,
)
from homeassistant.helpers import (
    entity_registry as er,
)
from homeassistant.helpers import (
    intent,
)
from homeassistant.util import dt as dt_util

from . import answer, repair, reply, slot_match, tool_router
from .const import (
    ACTION_ARG,
    ALL_WHEN_UNNAMED,
    ASSISTANT,
    CONF_MUSIC_PLAYER,
    DEVICE_CLASS_DOMAINS,
    FALLBACK_DOMAINS,
    HEBREW_MONTHS,
    LIST_INTEGRATIONS,
    LIST_ITEM_KEY,
    MUSIC_INTEGRATION,
    NAME_ADDRESSED,
    NON_SERVICE_ARGS,
    QUERY_TOOLS,
    ROOM_MEMORY_SECONDS,
    ROUTINE_SIBLING,
    SERVICE_MAP,
    TOOL_ARGS,
    TOOL_DOMAIN,
    WEATHER_STATES_HE,
)
from .hebrew_text import normalise

_LOGGER = logging.getLogger(__name__)

#: Needle's countdown behaviours, as Home Assistant's voice-timer intents.
_TIMER_INTENTS: dict[str, str] = {
    "timer_start": intent.INTENT_START_TIMER,
    "timer_cancel": intent.INTENT_CANCEL_TIMER,
    "timer_pause": intent.INTENT_PAUSE_TIMER,
    "timer_resume": intent.INTENT_UNPAUSE_TIMER,
    "timer_add": intent.INTENT_INCREASE_TIMER,
    "timer_less": intent.INTENT_DECREASE_TIMER,
    "timer_status": intent.INTENT_TIMER_STATUS,
}

#: The climate behaviours a plug can stand in for, and the switch service.
_PLUGGED_CLIMATE: dict[str, str] = {
    "climate_turn_on": "turn_on", "climate_turn_off": "turn_off"}

#: Units as they are said rather than written: TTS reads "°C" as letters.
_UNITS: dict[str, str] = {"°C": "מעלות", "°F": "מעלות פרנהייט", "%": "אחוז"}


def _spoken_unit(unit: Any) -> str:
    """A sensor's unit the way the answer says it."""
    return _UNITS.get(unit, unit) if isinstance(unit, str) else ""


@dataclass
class CallOutcome:
    """What happened to one tool call."""
    tool: str
    ok: bool
    detail: str = ""
    entities: int = 0
    speech: str | None = None
    # The entities a *question* was answered from. Home Assistant's
    # conversation API distinguishes `action_done` from `query_answer`, and the
    # second carries the states it answered about so a caller can do something
    # with them rather than only hear a sentence. Separate from `entities`,
    # which is a count the spoken reply uses; this is the list itself, and it
    # stays empty for anything that actuates.
    answered_from: tuple[str, ...] = ()


class CallExecutor:
    """Executes Needle tool calls against Home Assistant."""

    def __init__(self, hass: HomeAssistant, entry: Any = None) -> None:
        self.hass = hass
        self.slots = slot_match.SlotIndex(hass)
        # The config entry rather than a snapshot of its options: Home
        # Assistant replaces the options mapping when the user saves the
        # dialog, so a copy taken at setup would go stale the first time
        # somebody changed the default speaker.
        self._entry = entry
        # conversation_id -> (when, area_ids). Bounded by
        # ROOM_MEMORY_SECONDS on read and by the fact that a household holds
        # one conversation at a time; see `_remembered_area`.
        self._recent_area: dict[str, tuple[float, list[str]]] = {}

    @property
    def options(self) -> dict[str, Any]:
        return dict(getattr(self._entry, "options", None) or {})

    # -- targeting ----------------------------------------------------------
    def _device_area_id(self, device_id: str | None) -> str | None:
        if not device_id:
            return None
        device = dr.async_get(self.hass).async_get(device_id)
        if device is None:
            return None
        if device.area_id:
            return device.area_id
        return None

    # -- what the last turn was about ---------------------------------------
    def _remember_area(self, conversation_id: str | None,
                       area_ids: list[str]) -> None:
        """Note the room this conversation just resolved.

        Expired entries are dropped on the way in. A conversation that never
        gets a second turn would otherwise leave its room here for the life of
        the process, and a household holds thousands of conversations.
        """
        if not (conversation_id and area_ids):
            return
        now = monotonic()
        for stale in [key for key, (when, _) in self._recent_area.items()
                      if now - when > ROOM_MEMORY_SECONDS]:
            del self._recent_area[stale]
        self._recent_area[conversation_id] = (now, list(area_ids))

    def _remembered_area(self, conversation_id: str | None) -> list[str]:
        """The room the last turn of this conversation named, if it is fresh.

        Deliberately not a conversation *history* - the model never sees this,
        and cannot: a Hebrew character costs 1.87 tokens against a 256-token
        window, so a previous turn would eat half the context to say what one
        registry lookup says exactly. This is one slot, remembered outside the
        model, which is the same division of labour as everything else here.

        ``monotonic`` rather than wall-clock time so a clock change cannot make
        a stale room look fresh.
        """
        if not conversation_id:
            return []
        remembered = self._recent_area.get(conversation_id)
        if remembered is None:
            return []
        when, area_ids = remembered
        if monotonic() - when > ROOM_MEMORY_SECONDS:
            del self._recent_area[conversation_id]
            return []
        return list(area_ids)

    def _device_class(self, tool: str, target: str, utterance: str,
                      args: dict[str, Any]) -> str | None:
        """Which kind of thing inside a domain that holds several."""
        if target not in DEVICE_CLASS_DOMAINS:
            return None
        if utterance and (said := slot_match.setting_from(
                utterance, "device_class")):
            return said
        guess = args.get("device_class")
        return guess if isinstance(guess, str) else None

    def _target_area(self, device_id: str | None, utterance: str = "",
                     index: int = 0, total: int = 1,
                     conversation_id: str | None = None,
                     floor: str | None = None
                     ) -> tuple[list[str], bool, bool]:
        """Resolve the target areas from what was said.

        Returns ``(area_ids, is_all, unresolvable)``. The list is usually one
        room; it is longer when one order named several - "turn off the light
        in the living room and in the kitchen" is one call and two rooms.

        ``unresolvable`` is the important one. If the speaker named a room and
        this house does not have it, the command must fail rather than widen.
        Without that, "turn on the light in the garage" in a house with no
        garage falls through to an unconstrained match and switches on every
        light in the building. Knowing a room was named is a separate question
        from knowing which one, and ``slot_match.names_a_room`` answers it from
        the project's whole Hebrew room lexicon rather than from this house's
        areas.
        """
        if utterance:
            if slot_match.mentions_whole_home(utterance):
                return [], True, False
            area_ids = self.slots.areas_for_call(utterance, index, total)
            if area_ids:
                self._remember_area(conversation_id, area_ids)
                return area_ids, False, False
            # A floor is a set of rooms. Consulted after rooms and before
            # "all the lights", so a sentence naming both a room and its floor
            # means the room - the more specific of the two - and one naming
            # only the floor reaches every area on it rather than the whole
            # house. See `slot_match.areas_on_floor`.
            floor_areas = self.slots.areas_on_floor(utterance)
            if floor_areas:
                _LOGGER.debug("a floor was named; targeting %s", floor_areas)
                return floor_areas, False, False
            # The model's own floor slug, for the phrasing the lexicon does
            # not carry. Same standing as its area slug and consulted for the
            # same reason the area slug is not: the sentence is right far more
            # often, so it goes first and this is what is left.
            if floor and (slug_areas := self.slots.areas_on_floor_slug(floor)):
                _LOGGER.debug("the model named floor %r; targeting %s",
                              floor, slug_areas)
                return slug_areas, False, False

            # "turn off all the lights" - every device, no place named.
            if slot_match.mentions_every_device(utterance):
                return [], True, False
            if slot_match.names_a_room(utterance):
                fallback = self._device_area_id(device_id)
                if fallback:
                    _LOGGER.debug(
                        "a room was named but this installation has no such "
                        "area; using the device's own area")
                    return [fallback], False, False
                _LOGGER.warning(
                    "%r names a room this installation does not have, and there "
                    "is no device area to fall back on; refusing rather than "
                    "targeting the whole house", utterance)
                return [], False, True

        # No room named: "wherever I am". The satellite's own area is the best
        # answer and needs no memory - a speaker in the bedroom saying "turn on
        # the light" means that room whatever was said a minute ago.
        own = self._device_area_id(device_id)
        if own:
            return [own], False, False

        # Nothing named and the satellite belongs to no area. This is the one
        # place a previous turn is worth consulting, and it is worth it because
        # of what it replaces: an empty list here means *unconstrained*, so
        # "תכבה את האור" typed into the web interface reaches every light in
        # the house. Inheriting the room the same conversation resolved seconds
        # ago is strictly better than that, and it can never override a room
        # the sentence named or a room the device is in - both return above.
        if (inherited := self._remembered_area(conversation_id)):
            _LOGGER.debug("no room named and no device area; this conversation "
                          "was about %s", inherited)
            return inherited, False, False
        return [], False, False

    def _match_entities(self, domain: str, area_ids: list[str],
                        all_areas: bool,
                        device_class: str | None = None) -> list[str]:
        """Entities of ``domain`` in every named area, in the order named."""
        if all_areas or not area_ids:
            return self._match_in_area(domain, None, device_class)
        registry = ar.async_get(self.hass)
        found: list[str] = []
        for area_id in area_ids:
            area = registry.async_get_area(area_id)
            found.extend(self._match_in_area(
                domain, area.name if area else None, device_class))
        return list(dict.fromkeys(found))

    def _match_in_area(self, domain: str, area_name: str | None,
                       device_class: str | None = None) -> list[str]:
        """Entities of one domain in one area, optionally of one kind.

        ``device_class`` narrows a domain that holds several kinds of thing.
        A living room with both blinds and curtains has two `cover` entities
        and "תפתח את הווילונות בסלון" names one of them; without this both
        move. The word comes out of the sentence, matched against the list
        Home Assistant's own Hebrew leaders wrote - see
        ``slot_match.SETTING_WORDS["device_class"]``.

        **Narrowing that finds nothing widens rather than refuses.**
        ``device_class`` is optional on a cover entity and a great many
        integrations leave it unset, so a house whose blinds are plain covers
        would otherwise stop answering a command it answers today. The
        narrowing can only ever make an over-broad match narrower, never turn
        a working command into "לא מצאתי מכשיר מתאים".
        """
        classes = [device_class] if device_class else None
        found = self._constrained(domain, area_name, classes)
        if not found and classes:
            _LOGGER.debug("no %s of class %s; matching the whole domain",
                          domain, device_class)
            found = self._constrained(domain, area_name, None)
        return found

    def _constrained(self, domain: str, area_name: str | None,
                     classes: list[str] | None) -> list[str]:
        """Exposed entities only. A room whose light is not exposed has no
        light as far as this agent is concerned - there is no second try
        without the filter."""
        constraints = intent.MatchTargetsConstraints(
            domains=[domain],
            area_name=area_name,
            device_classes=classes,
            assistant=ASSISTANT,
        )
        result = intent.async_match_targets(self.hass, constraints)
        if not result.is_match:
            return []
        return [state.entity_id for state in result.states]

    def _exposed(self, entity_ids: Iterable[str]) -> list[str]:
        """``entity_ids`` without the ones the household kept from Assist."""
        return [eid for eid in entity_ids
                if slot_match.exposed(self.hass, eid)]

    def _exposed_in(self, domain: str) -> list[str]:
        """Every exposed entity of ``domain``."""
        return self._exposed(self.hass.states.async_entity_ids(domain))

    def _match_named(self, domain: str, utterance: str,
                     fallback: str | None) -> list[str]:
        """Find the scene, script, automation, timer or helper that was asked for.

        The sentence first, matched against the entities this installation
        actually has. Only if that finds nothing does the model's ``name`` slug
        get a turn, and it is a weak second: the fine-tune maps Hebrew onto
        about forty invented English slugs, so a household whose scene is called
        ``מצב סרט`` was never addressable through it. Measured engine output for
        this slot includes ``"name": "בקיה"`` and ``"name": "ב\\ufffdבי\\ufffdתנמה"``.
        """
        if utterance:
            found = self.slots.entities(utterance, domain)
            if found:
                return found
        return self._match_by_slug(domain, fallback) if fallback else []

    def _match_by_slug(self, domain: str, name: str) -> list[str]:
        """Find scene/script/automation/timer/input_boolean by slug or name."""
        want = str(name).strip().casefold().replace(" ", "_")
        exact = f"{domain}.{want}"
        if self.hass.states.get(exact):
            return self._exposed([exact])

        hits = []
        for state in self.hass.states.async_all(domain):
            if not slot_match.exposed(self.hass, state.entity_id):
                continue
            object_id = state.entity_id.split(".", 1)[1].casefold()
            friendly = str(state.attributes.get("friendly_name", "")).casefold()
            if (want in (object_id, friendly)
                    or want in object_id.split("_")
                    or want.replace("_", " ") in friendly):
                hits.append(state.entity_id)
        return hits

    # -- argument translation ----------------------------------------------
    def _service_data(self, tool: str, args: dict[str, Any],
                      entity_ids: list[str],
                      utterance: str = "") -> dict[str, Any]:
        """Model arguments -> Home Assistant service data."""
        allowed = TOOL_ARGS.get(tool, frozenset())
        data: dict[str, Any] = {
            k: v for k, v in args.items()
            if k not in NON_SERVICE_ARGS and k in allowed
        }

        # The slots the sentence names outright moved to `repair.settle`,
        # which runs them last for the same reason they ran first here:
        # they replace the model's answer rather than translating it, and
        # they are keyed on a behaviour the sentence is still allowed to
        # change. What arrives here already carries them.

        if tool == "media_set_volume":
            # HA takes volume_level as 0..1; the model speaks in percent.
            if "volume_pct" in data:
                data["volume_level"] = max(0.0, min(1.0, data.pop("volume_pct") / 100))
            if "volume_step_pct" in data:
                step = data.pop("volume_step_pct") / 100
                current = self._first_attr(entity_ids, "volume_level", 0.5)
                data["volume_level"] = max(0.0, min(1.0, current + step))

        elif tool == "climate_set_temperature":
            if "temperature_step" in data:
                step = data.pop("temperature_step")
                current = self._first_attr(entity_ids, "temperature", 23)
                data["temperature"] = max(7, min(35, current + step))

        elif tool == "timer_start":
            # Must carry into hours: the training data includes "שעתיים", and
            # "00:120:00" is not a duration Home Assistant accepts. Seconds
            # and hours are slots of their own since v11 - HassStartTimer has
            # all three, and "תעמיד טיימר לשעה וחצי" could only be said in
            # minutes before.
            if (total := self._seconds(data)) is not None:
                data["duration"] = (f"{total // 3600:02d}:"
                                    f"{total // 60 % 60:02d}:{total % 60:02d}")

        elif tool in ("timer_add", "timer_less"):
            # `timer.change` is one service with a signed duration, and its
            # own schema documents the integer-seconds form ("00:01:00, 60 or
            # -60"). Seconds rather than HH:MM:SS because a negative duration
            # string is not something the selector accepts.
            total = self._seconds(data) or 0
            data["duration"] = -total if tool == "timer_less" else total

        elif tool == "light_turn_on" and "color_temp_k" in data:
            # Home Assistant's own parameter name. The four values are the
            # ones `lists/he/lights.yaml` names, so this is the official
            # Hebrew list reaching the service it was written for.
            #
            # Coerced because the two sources disagree on type and both are
            # right: the schema declares an integer enum, and `SETTING_WORDS`
            # is a table of strings throughout. A Kelvin value arriving as
            # "2700" would be rejected by the service.
            try:
                data["color_temp_kelvin"] = int(data.pop("color_temp_k"))
            except (TypeError, ValueError):
                data.pop("color_temp_k", None)

        elif tool == "notify_send":
            # Take the message out of the sentence, not out of the model.
            # Hebrew reaches a tool argument as escape sequences - six exact
            # characters per letter - and the model gets them wrong: measured
            # output for this slot includes "끝4", a Hangul syllable
            # produced by dropping a hex digit. The sentence has the words.
            spoken = slot_match.extract_message(utterance) if utterance else None
            # Drop first, then set. The model's string must not survive even if
            # extraction fails: execute() refuses that case outright, and doing
            # it here too keeps the function honest on its own.
            data.pop("message", None)
            if spoken:
                data["message"] = spoken
            data.setdefault("title", "Home Assistant")

        elif tool == "broadcast":
            # Same rule, different service: `assist_satellite.announce` takes
            # the text under `message` and speaks it out loud.
            spoken = slot_match.extract_message(utterance) if utterance else None
            data.pop("message", None)
            if spoken:
                data["message"] = spoken

        # light.turn_on takes brightness_step_pct natively, so it passes through.
        return data

    @staticmethod
    def _seconds(data: dict[str, Any]) -> int | None:
        """Hours, minutes and seconds as one total, popped out of ``data``.

        ``None`` when the call carried no duration at all, which is what
        distinguishes "resume the timer" from "start a timer for nothing".
        """
        parts = [data.pop(k, None) for k in ("hours", "minutes", "seconds")]
        if all(v is None for v in parts):
            return None
        hours, minutes, seconds = (int(v or 0) for v in parts)
        return hours * 3600 + minutes * 60 + seconds

    def _first_attr(self, entity_ids: list[str], attr: str, default: float) -> float:
        for eid in entity_ids:
            state = self.hass.states.get(eid)
            if state and (val := state.attributes.get(attr)) is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
        return default

    # -- execution ----------------------------------------------------------
    async def execute(self, call: dict[str, Any], device_id: str | None,
                      context: Context, utterance: str = "",
                      index: int = 0, total: int = 1,
                      conversation_id: str | None = None) -> CallOutcome:
        """Run one tool call. ``index``/``total`` place it among its siblings,
        which is how a two-room sentence gets its two rooms in the right order.
        """
        name = call.get("name", "")
        # Everything between the model's answer and a service call - the
        # virtual-id decode, the direction guard, the slot fills, the
        # invented-argument strip - is :mod:`repair`, which the evaluation
        # harness runs too. It used to be written out here and transcribed
        # there, and the transcription drifted three times in one session.
        tool, args = repair.settle(name, call.get("arguments"), utterance)
        if not tool:
            action = (call.get("arguments") or {}).get(ACTION_ARG)
            return CallOutcome(name, False, f"unknown tool {name}"
                               + (f" action {action!r}" if action else ""))

        # A countdown on the satellite itself, as Home Assistant's own agent
        # runs one - unless the sentence named a timer helper of the house's.
        if tool in _TIMER_INTENTS and (timed := await self._voice_timer(
                tool, args, device_id, context, utterance)) is not None:
            return timed

        if tool in QUERY_TOOLS:
            return await self._answer_query(tool, args, device_id, utterance,
                                            index, total, conversation_id)

        if tool == "music_play":
            return await self._play_music(args, device_id, context, utterance,
                                          index, total)

        if tool not in SERVICE_MAP:
            return CallOutcome(tool, False, f"unknown tool {tool}")

        domain, service = SERVICE_MAP[tool]
        # Where to look for entities, which is not always where the
        # service lives - see const.TOOL_DOMAIN.
        target = TOOL_DOMAIN[tool]

        if tool in NAME_ADDRESSED:
            named_domain = NAME_ADDRESSED[tool]
            entity_ids = self._match_named(named_domain, utterance,
                                           args.get("name"))
            for sibling in (ROUTINE_SIBLING.get(tool, ()) if not entity_ids
                            else ()):
                # See ROUTINE_SIBLING: the registry knows whether this
                # household's "אווירת ערב" is a scene or a script, and whether
                # its "מצב חופשה" is a helper or one of those two.
                entity_ids = self._match_named(
                    NAME_ADDRESSED[sibling], utterance, args.get("name"))
                if entity_ids:
                    _LOGGER.debug("%s is a %s here, not a %s", args.get("name"),
                                  NAME_ADDRESSED[sibling], named_domain)
                    tool = sibling
                    domain, service = SERVICE_MAP[tool]
                    break
            if (not entity_ids and not args.get("name")
                    and tool in ALL_WHEN_UNNAMED):
                # "cancel the timer" with nothing to disambiguate: all of them.
                entity_ids = self._exposed_in(named_domain)
        elif tool == "broadcast":
            # `HassBroadcast` -> `assist_satellite.announce`. Same rule as
            # notify_send: the words come out of the sentence, never out of
            # the model, because Hebrew reaches a tool argument as escape
            # sequences the model gets wrong. What differs is the audience -
            # this speaks out loud in the house, that one buzzes a phone.
            if not slot_match.extract_message(utterance):
                return CallOutcome(tool, False, "no message in the sentence")
            entity_ids = self._exposed_in("assist_satellite")
        elif tool in LIST_INTEGRATIONS["todo"]:
            return await self._edit_list(tool, args, context, utterance)
        elif tool == "notify_send":
            # The words have to come out of the sentence - see _service_data for
            # why the model's own string is never safe to deliver. Its docstring
            # gives None the meaning "do not send"; honour that here rather than
            # notifying a phone with whatever survived decoding.
            if not slot_match.extract_message(utterance):
                return CallOutcome(tool, False, "no message in the sentence")
            entity_ids = self._exposed_in("notify")
        else:
            # A device named outright beats the room it stands in.
            entity_ids = (self.slots.entities(utterance, target)
                          if utterance and target in slot_match.NAMEABLE_DOMAINS
                          else [])
            if entity_ids:
                _LOGGER.debug("targeting named entities %s", entity_ids)
            else:
                area_ids, all_areas, unresolvable = self._target_area(
                    device_id, utterance, index, total, conversation_id,
                    args.get("floor"))
                if unresolvable:
                    return CallOutcome(tool, False, "no matching entities")
                # Which *kind*, for the domains that hold several. "תפתח את
                # הווילונות בסלון" and "תפתח את התריסים בסלון" are two
                # commands in a room that has both, and were one before this.
                #
                # The sentence first and the model second, which is the order
                # every slot in this module uses. The model's own guess is
                # consulted only where the sentence named no kind at all -
                # narrowing on a wrong class finds nothing, which is a refusal
                # rather than a wrong action, and it is still worth having
                # because a house can call a blind something this lexicon does
                # not carry.
                entity_ids = self._match_entities(
                    target, area_ids, all_areas,
                    self._device_class(tool, target, utterance, args))

                # Nothing of the primary domain in the room. Before refusing,
                # try the domains this tool stands in for: a boiler is switched
                # on with the same Hebrew verb as a plug, a valve opens with the
                # verb a blind opens with, and three of the eleven domains Home
                # Assistant exposes to Assist by default had no route here at
                # all. Reached only when the primary domain found nothing, so it
                # can turn a refusal into an action and never one action into a
                # different one.
                for fallback, its_domain, its_service in \
                        FALLBACK_DOMAINS.get(tool, ()):
                    if entity_ids:
                        break
                    entity_ids = self._match_entities(
                        fallback, area_ids, all_areas)
                    if entity_ids:
                        _LOGGER.debug("no %s here, but a %s - %r",
                                      target, fallback, utterance)
                        domain, service = its_domain, its_service

                # An air conditioner on a smart plug is a switch, and the
                # household's kids' room has exactly that: "מזגן חדר ילדים"
                # on a localtuya socket. "תדליק את המזגן בחדר ילדים" is in its
                # log twice and found no climate entity. Only a switch whose
                # own name says it is the air conditioner, in the room asked
                # for: never any switch that happens to be there.
                if not entity_ids and tool in _PLUGGED_CLIMATE:
                    entity_ids = [
                        eid for eid in self._match_entities(
                            "switch", area_ids, all_areas)
                        if self._names_climate(eid)]
                    if entity_ids:
                        domain, service = "switch", _PLUGGED_CLIMATE[tool]

        if not entity_ids:
            return self._nothing_found(tool, target, *(
                fallback for fallback, _, _ in FALLBACK_DOMAINS.get(tool, ())))

        data = self._service_data(tool, args, entity_ids, utterance)
        return await self._call(domain, service,
                                {"entity_id": entity_ids, **data},
                                context, tool, len(entity_ids))

    # -- lists ---------------------------------------------------------------
    async def _edit_list(self, tool: str, args: dict[str, Any],
                         context: Context, utterance: str) -> CallOutcome:
        """Add, complete or remove an item on a shopping or to-do list.

        `todo` is one of the eleven domains Home Assistant exposes to Assist by
        default, and a household could see its shopping list offered to the
        assistant and get "לא מצאתי מכשיר מתאים" - there was no route here at
        all before v11.

        Which integration serves the request is decided by the registry rather
        than by the model, for the same reason `ROUTINE_SIBLING` exists: a
        household has the modern `todo` domain, or the legacy `shopping_list`
        integration, or both, and the sentence cannot know which. The two do
        not even share a vocabulary - `todo` completes an item with
        `update_item` and a status, `shopping_list` with `complete_item` - so
        guessing would fail rather than merely mis-target.

        The item itself comes out of the sentence. Hebrew reaches a tool
        argument as escape sequences, six exact characters per letter, and
        model gets them wrong; see `_service_data` for the measurement that
        settled it for `notify_send`.
        """
        item = slot_match.extract_item(utterance) if utterance else None
        if not item:
            return CallOutcome(tool, False, "no item named in the sentence")

        wanted = (slot_match.setting_from(utterance, "list") if utterance
                  else None) or args.get("list")
        entity_ids = self.slots.list_entities(utterance, wanted)
        if entity_ids:
            kind = "todo"
        elif self._shopping_list_hidden():
            # The legacy service writes to the same list its `todo` entity
            # shows, so going through it would reach a list kept from Assist.
            return CallOutcome(tool, False, "no list in this installation")
        elif self.hass.services.has_service("shopping_list", "add_item"):
            kind, entity_ids = "shopping", []
        else:
            return CallOutcome(tool, False, "no list in this installation")

        domain, service, extra = LIST_INTEGRATIONS[kind][tool]
        data: dict[str, Any] = {LIST_ITEM_KEY[kind]: item, **extra}
        if kind == "todo":
            data["entity_id"] = entity_ids
        return await self._call(domain, service, data, context, tool,
                                max(len(entity_ids), 1))

    def _shopping_list_hidden(self) -> bool:
        """Does the `shopping_list` integration's own list exist, unexposed?"""
        return any(
            entry.domain == "todo" and entry.platform == "shopping_list"
            and not slot_match.exposed(self.hass, entry.entity_id)
            for entry in er.async_get(self.hass).entities.values())

    # -- music --------------------------------------------------------------
    def _music_players(self, area_ids: list[str], all_areas: bool) -> list[str]:
        """Music Assistant players, narrowed to an area when one was named.

        ``music_assistant.play_media`` targets media_player entities that the
        music_assistant integration provides - its own service definition says
        so - so an ordinary Sonos or Chromecast entity is not a legal target
        even though it plays audio. The registry's ``platform`` field is the
        same test the service applies.
        """
        registry = er.async_get(self.hass)
        # The speaker chosen in this integration's own options counts as
        # exposed: picking it there is the household saying it may be used.
        # The household's chosen Sonos was not exposed to Assist, so every
        # request went to the other players instead. And a player that is
        # unavailable is no player - `play_media` on one fails the whole call,
        # and the household has three of them.
        chosen = self.options.get(CONF_MUSIC_PLAYER)
        players = [
            entry.entity_id
            for entry in registry.entities.values()
            if entry.domain == "media_player"
            and entry.platform == MUSIC_INTEGRATION
            and not entry.disabled_by
            and (entry.entity_id == chosen
                 or slot_match.exposed(self.hass, entry.entity_id))
            and (state := self.hass.states.get(entry.entity_id)) is not None
            and state.state != "unavailable"
        ]
        if not players or all_areas or not area_ids:
            return players
        in_area = [
            eid for eid in players
            if (entry := registry.async_get(eid))
            and (entry.area_id or self._device_area_id(entry.device_id)) in area_ids
        ]
        # A named room with no Music Assistant player in it falls back to every
        # player rather than to silence: the caller has already decided the
        # room is real, and the configured default is checked next.
        return in_area or players

    async def _play_music(self, args: dict[str, Any], device_id: str | None,
                          context: Context, utterance: str,
                          index: int, total: int) -> CallOutcome:
        """Search Music Assistant for what the sentence named, and play it.

        Three things can happen, and all three are ordinary:

        * The sentence named something - play it.
        * The sentence asked for music without naming any - "תנגן מוזיקה
          בסלון". There is nothing to search for, so this resumes playback,
          which is what the words mean.
        * This house has no Music Assistant at all. The tool then degrades to
          ``media_player.media_play`` on whatever speaker the room has, so a
          household without it is no worse off than before the tool existed.
        """
        area_ids, all_areas, unresolvable = self._target_area(
            device_id, utterance, index, total)
        if unresolvable:
            return CallOutcome("music_play", False, "no matching entities")

        players = self._music_players(area_ids, all_areas)
        request = slot_match.extract_music(utterance) if utterance else None

        if not players:
            _LOGGER.debug("no Music Assistant player; resuming playback instead")
            speakers = self._match_entities("media_player", area_ids, all_areas)
            if not speakers:
                return CallOutcome("music_play", False, "no matching entities")
            return await self._call("media_player", "media_play",
                                    {"entity_id": speakers}, context, "music_play",
                                    len(speakers))

        if len(players) > 1 and (chosen := self._configured_player(players)):
            players = [chosen]

        if request is None:
            return await self._call("media_player", "media_play",
                                    {"entity_id": players}, context, "music_play",
                                    len(players))

        data: dict[str, Any] = {"entity_id": players, "media_id": request.media_id}
        # The sentence beats the model. It said "the album Shablul" in words;
        # the model guessed from five options.
        media_type = request.media_type or args.get("media_type")
        if media_type:
            data["media_type"] = media_type
        if request.artist:
            data["artist"] = request.artist
        return await self._call(*SERVICE_MAP["music_play"], data, context,
                                "music_play", len(players),
                                speech=f"מנגן {request.media_id}")

    def _configured_player(self, players: list[str]) -> str | None:
        """The speaker chosen in the options, if it is still a real player."""
        chosen = self.options.get(CONF_MUSIC_PLAYER)
        return chosen if chosen in players else None

    async def _forecast_day(self, state: Any, day: int) -> dict[str, Any] | None:
        """One day of `weather.get_forecasts`, or ``None``.

        ``None`` covers all three ways this can come up empty - the entity does
        not do daily forecasts, the service failed, the list is shorter than
        the day asked for - and the caller says so rather than answering with
        today's sky under tomorrow's name.
        """
        # WeatherEntityFeature.FORECAST_DAILY. Named rather than imported: the
        # `weather` component is not a dependency of this integration and
        # importing it would make it one.
        if not int(state.attributes.get("supported_features") or 0) & 1:
            return None
        try:
            response = await self.hass.services.async_call(
                "weather", "get_forecasts", {"type": "daily"},
                target={"entity_id": state.entity_id},
                blocking=True, return_response=True)
        except Exception as err:  # unsupported, unavailable, malformed
            _LOGGER.error("weather.get_forecasts failed: %s", err)
            return None
        # `ServiceResponse` is arbitrary JSON as far as the type system is
        # concerned, so every step down into it is checked rather than assumed.
        entry = (response or {}).get(state.entity_id)
        if not isinstance(entry, dict):
            return None
        days = entry.get("forecast")
        if not isinstance(days, list) or day >= len(days):
            return None
        wanted = days[day]
        return wanted if isinstance(wanted, dict) else None

    async def _call(self, domain: str, service: str, data: dict[str, Any],
                    context: Context, tool: str, entities: int,
                    speech: str | None = None) -> CallOutcome:
        """One service call, with the failure path every caller needs."""
        try:
            await self.hass.services.async_call(
                domain, service, data, blocking=True, context=context)
        except Exception as err:  # service validation, unavailable device, ...
            _LOGGER.error("%s.%s failed: %s", domain, service, err)
            return CallOutcome(tool, False, str(err))
        return CallOutcome(tool, True, entities=entities, speech=speech)

    # -- read-only ----------------------------------------------------------
    async def _answer_query(self, tool: str, args: dict[str, Any],
                            device_id: str | None, utterance: str = "",
                            index: int = 0, total: int = 1,
                            conversation_id: str | None = None) -> CallOutcome:
        # `HassGetCurrentTime` and `HassGetCurrentDate`. Two built-in intents
        # that needed no device, no registry and no model call - only Home
        # Assistant's own configured timezone, which `dt_util.now` reads.
        if tool == "get_time":
            now = dt_util.now()
            return CallOutcome(tool, True, speech=f"השעה {now.hour}:{now.minute:02d}")
        if tool == "get_date":
            now = dt_util.now()
            return CallOutcome(
                tool, True,
                speech=f"{now.day} ב{HEBREW_MONTHS[now.month - 1]} {now.year}")

        # `HassTimerStatus`. Answering it by calling `timer.start` - which is
        # what the shortlist used to make happen - restarts the very countdown
        # somebody wanted to know about.
        if tool == "timer_status":
            return self._answer_timer(tool, args, utterance)

        if tool == "get_weather":
            # Exposed only, as Home Assistant's own `HassGetWeather` does.
            states = [st for st in self.hass.states.async_all("weather")
                      if slot_match.exposed(self.hass, st.entity_id)]
            if not states:
                return CallOutcome(tool, False, "no weather entity")
            st = states[0]
            # "מה הלחות בחוץ" asks for one number, not the sky. The outdoor
            # sensor if the house exposes one, the weather entity's own
            # reading otherwise.
            if utterance and answer.asks_reading(utterance) == "humidity":
                outdoor = [r for r in self._readings("humidity", None)
                           if r[0] == "חוץ"]
                humidity = (outdoor[0][1] if outdoor
                            else st.attributes.get("humidity"))
                if isinstance(humidity, (int, float)):
                    return CallOutcome(
                        tool, True, speech=answer.outdoor_humidity(humidity),
                        entities=1, answered_from=(
                            outdoor[0][2] if outdoor else st.entity_id,))
            # Which day was asked for. The slot existed and nothing read it,
            # so "ירד גשם מחר" was answered with today's sky - a wrong answer
            # rather than a missing one, and the sentence had said so plainly.
            day = (slot_match.day_offset_from(utterance) or 0) if utterance else 0
            condition, temp = st.state, st.attributes.get("temperature")
            if day > 0:
                forecast = await self._forecast_day(st, day)
                if forecast is None:
                    return CallOutcome(tool, False, "no forecast for that day")
                condition = forecast.get("condition") or st.state
                temp = forecast.get("temperature", forecast.get("templow"))
            # The raw state is an English slug; say it in Hebrew.
            parts = [f"מזג האוויר {WEATHER_STATES_HE.get(condition, condition)}"]
            if temp is not None:
                parts.append(f"{round(float(temp))} מעלות")
            if day:
                parts.insert(0, "מחר" if day == 1 else "מחרתיים")
            return CallOutcome(tool, True, speech=", ".join(parts),
                               entities=1, answered_from=(st.entity_id,))

        # Which domain to look at comes out of the sentence, for the same
        # reason the area does: the router types a state question correctly on
        # 98.0% of the generated rows, against 0.9% argument F1 for the model
        # on this slot. "מה המצב של החלון" is a window contact, not a blind,
        # and the model has never once got that right. Its own guess is the
        # fallback for the sentences the nouns do not reach.
        domain = (tool_router.query_domain(utterance) if utterance else None) \
            or args.get("domain") or "light"

        # A number, not a state: "מה הטמפרטורה בסלון" asks for 26 degrees, and
        # answering it from the air conditioner's on/off state said "לא, מזגן
        # סלון" in the household's log.
        if (utterance and domain in ("climate", "sensor")
                and (kind := answer.asks_reading(utterance))):
            return self._answer_reading(tool, kind, device_id, utterance,
                                        index, total, conversation_id)

        entity_ids = (self.slots.entities(utterance, domain)
                      if utterance and domain in slot_match.NAMEABLE_DOMAINS
                      else [])
        if not entity_ids:
            area_ids, all_areas, unresolvable = self._target_area(
                device_id, utterance, index, total, conversation_id)
            if unresolvable:
                return CallOutcome(tool, False, "no matching entities")
            entity_ids = self._match_entities(domain, area_ids, all_areas)
            if not entity_ids and domain == "climate":
                # The air conditioner on a plug, as in `execute`.
                entity_ids = [eid for eid in self._match_entities(
                    "switch", area_ids, all_areas) if self._names_climate(eid)]
        if not entity_ids:
            return self._nothing_found(tool, domain)

        on, off, values = [], [], []
        # (name, raw state, the state in Hebrew), for `answer`.
        spoken: list[tuple[str, str, str]] = []
        for eid in entity_ids:
            # A separate name from the weather `st` above: that one is always a
            # state, this one is whatever the registry still has, which for an
            # entity removed mid-sentence is nothing.
            state = self.hass.states.get(eid)
            if state is None:
                continue
            name = state.attributes.get("friendly_name", eid)
            if domain in ("sensor",):
                unit = _spoken_unit(state.attributes.get("unit_of_measurement"))
                values.append(f"{name} כרגע {state.state} {unit}".strip())
                continue
            spoken.append((name, state.state, answer.state_word(
                eid.split(".")[0], state.state,
                state.attributes.get("device_class"))))
            if answer.is_active(state.state):
                on.append(name)
            else:
                off.append(name)

        # "אילו אורות דולקים" asks for the lights that are *on*, not for all of
        # them. Without the filter the answer is "3 פעילים, 2 כבויים", which is
        # true and is not what was asked. The state word comes out of the
        # sentence against Home Assistant's own Hebrew list - see
        # `slot_match.SETTING_WORDS["state"]`.
        #
        # Only this branch is new: a question that names no state answers
        # exactly as it did before, so the phrasing every existing test asserts
        # is untouched. And it is `state_filter` rather than the state word on
        # its own, because "תבדוק אם האור בגן דולק" wants yes or no - reading
        # the word alone turned 127 such questions into lists.
        if (wanted := slot_match.state_filter(utterance) if utterance else None):
            named = on if wanted in ("on", "open") else off
            return CallOutcome(
                tool, True, entities=len(entity_ids),
                speech=self._say_which(utterance, named, len(entity_ids)),
                answered_from=tuple(entity_ids))

        # A yes-or-no question names the state it is asking about, and the
        # answer is about *that* state. "האם האור כבוי" asked of a light that
        # is off is "כן"; reading every question as "is it on" said "לא".
        asked = (slot_match.setting_from(utterance, "state")
                 if utterance else None)
        if values:
            speech = ", ".join(values[:4])
        elif not spoken:
            return CallOutcome(tool, False, "no matching entities")
        elif asked:
            speech = answer.answer_yes_no(
                asked, spoken, every="כל" in normalise(utterance).split())
        else:
            speech = answer.describe(spoken, domain)
        return CallOutcome(tool, True, speech=speech, entities=len(entity_ids),
                           answered_from=tuple(entity_ids))

    def _names_climate(self, entity_id: str) -> bool:
        """Does this entity's name, or one of its aliases, say air conditioner."""
        state = self.hass.states.get(entity_id)
        entry = er.async_get(self.hass).async_get(entity_id)
        names = [state.attributes.get("friendly_name", "") if state else "",
                 *((entry.aliases or ()) if entry else ())]
        return any(isinstance(name, str) and name
                   and tool_router.query_domain(name) == "climate"
                   for name in names)

    def _nothing_found(self, tool: str, *domains: str) -> CallOutcome:
        """No match - and whether the house exposes any of these at all.

        The household's vacuum was taken out of Assist, and "מה מצב השואב"
        was answered "באיזה חדר", which no room can satisfy.
        """
        if any(self._exposed_in(domain) for domain in domains) or (
                tool in _PLUGGED_CLIMATE and any(
                    self._names_climate(eid)
                    for eid in self._exposed_in("switch"))):
            return CallOutcome(tool, False, reply.NO_TARGET)
        return CallOutcome(tool, False, reply.NOTHING_EXPOSED)

    # -- voice timers -------------------------------------------------------
    async def _voice_timer(self, tool: str, args: dict[str, Any],
                           device_id: str | None, context: Context,
                           utterance: str) -> CallOutcome | None:
        """Run a countdown through Home Assistant's own timer intents.

        `timer_control` used to reach `timer.*` helper entities and nothing
        else, so in a house whose only timers are automation helpers - the
        household this was written for has three, none exposed - "תפעיל טיימר
        לחמש דקות" could not work at all. A Voice PE or an ESPHome satellite
        keeps its own countdowns (`HassStartTimer` and its siblings), rings
        when one ends and shows it on its LEDs, and that is what Home
        Assistant's own Hebrew agent uses. ``None`` means "not this way": the
        device keeps no timers, or the sentence named a helper that exists.
        """
        if not device_id or not async_device_supports_timers(self.hass,
                                                             device_id):
            return None
        name = args.get("name")
        if (name or utterance) and self._match_named("timer", utterance, name):
            return None
        duration = {unit: value for unit, value in (
            slot_match.duration_from(utterance) if utterance else {}).items()
            if value} or {unit: int(args[unit]) for unit in
                          ("hours", "minutes", "seconds") if args.get(unit)}
        # The model's `name` is not passed on: it is an invented English slug
        # far more often than a name anybody said, and a voice timer labelled
        # with one is announced with it. Unnamed, "בטל את הטיימר" cancels the
        # satellite's countdowns, which is what Home Assistant's own agent
        # does with the same sentence when only one is running.
        intent_type = _TIMER_INTENTS[tool]
        if tool == "timer_cancel":
            intent_type = intent.INTENT_CANCEL_ALL_TIMERS
        slots: dict[str, Any] = {}
        if tool in ("timer_start", "timer_add", "timer_less"):
            if not duration:
                return CallOutcome(tool, False, "no duration in the sentence")
            slots.update({unit: {"value": value}
                          for unit, value in duration.items()})
        try:
            response = await intent.async_handle(
                self.hass, "needle_assist", intent_type, slots,
                context=context, language="he", assistant=ASSISTANT,
                device_id=device_id)
        except intent.IntentHandleError as err:
            # No timer to act on is an answer, not a failure.
            _LOGGER.debug("%s: %s", intent_type, err)
            return CallOutcome(tool, True, speech="אין טיימר פעיל")
        except intent.IntentError as err:
            _LOGGER.error("%s failed: %s", intent_type, err)
            return CallOutcome(tool, False, str(err))
        if tool == "timer_status":
            timers = (response.speech_slots or {}).get("timers") or []
            return CallOutcome(tool, True, speech=answer.timers_left(timers))
        if (intent_type == intent.INTENT_CANCEL_ALL_TIMERS
                and not (response.speech_slots or {}).get("canceled")):
            return CallOutcome(tool, True, speech="אין טיימר פעיל")
        return CallOutcome(tool, True, speech=answer.timer_done(tool, duration))

    # -- readings -----------------------------------------------------------
    def _area_name(self, entity_id: str) -> str | None:
        """The name of the area an entity stands in, its own or its device's."""
        entry = er.async_get(self.hass).async_get(entity_id)
        if entry is None:
            return None
        area_id = entry.area_id or self._device_area_id(entry.device_id)
        area = ar.async_get(self.hass).async_get_area(area_id) if area_id else None
        return area.name if area else None

    def _readings(self, kind: str, area_name: str | None
                  ) -> list[tuple[str | None, float, str]]:
        """``(area, value, entity_id)`` for every reading of ``kind`` here.

        A dedicated sensor first and the air conditioner's own thermometer
        second, per area: the sensor measures the room, the unit measures the
        air at its intake. Sensors that measure a machine are left out - see
        `answer.measures_a_room`.
        """
        sensor_class = "temperature" if kind == "temperature" else "humidity"
        attribute = ("current_temperature" if kind == "temperature"
                     else "current_humidity")
        by_area: dict[str | None, tuple[float, str]] = {}
        for eid in self._constrained("sensor", area_name, [sensor_class]):
            state = self.hass.states.get(eid)
            name = state.attributes.get("friendly_name", eid) if state else ""
            if state is None or not answer.measures_a_room(name):
                continue
            try:
                value = float(state.state)
            except ValueError:
                continue
            where = self._area_name(eid)
            if where is None and "חוץ" in normalise(name):
                where = "חוץ"
            by_area.setdefault(where, (value, eid))
        for eid in self._constrained("climate", area_name, None):
            state = self.hass.states.get(eid)
            current = state.attributes.get(attribute) if state else None
            if isinstance(current, (int, float)):
                by_area.setdefault(self._area_name(eid), (float(current), eid))
        return [(where, value, eid) for where, (value, eid) in by_area.items()]

    def _answer_reading(self, tool: str, kind: str, device_id: str | None,
                        utterance: str, index: int, total: int,
                        conversation_id: str | None) -> CallOutcome:
        """"מה הטמפרטורה בסלון" -> "בסלון 26 מעלות".

        With no room named, the room the satellite is in - and when that room
        has no thermometer, every room that has one. "מה הטמפרטורה" from the
        hall used to be answered "באיזה חדר", and the hall has none.
        """
        area_ids, all_areas, unresolvable = self._target_area(
            device_id, utterance, index, total, conversation_id)
        if unresolvable:
            return CallOutcome(tool, False, "no matching entities")
        registry = ar.async_get(self.hass)
        found: list[tuple[str | None, float, str]] = []
        if area_ids and not all_areas:
            for area_id in area_ids:
                area = registry.async_get_area(area_id)
                found.extend(self._readings(kind, area.name if area else None))
        if not found and (all_areas or not slot_match.names_a_room(utterance)):
            found = self._readings(kind, None)
        if not found:
            return self._nothing_found(tool, "sensor", "climate")
        # Rooms first, then outdoors, then whatever has no area.
        found.sort(key=lambda r: (r[0] is None, r[0] == "חוץ"))
        if len(found) == 1:
            where, value, _ = found[0]
            speech = answer.reading(kind, value, where)
        else:
            speech = ", ".join(answer.reading(kind, value, where)
                               for where, value, _ in found[:3]
                               if where is not None) or answer.reading(
                kind, found[0][1], None)
        return CallOutcome(tool, True, speech=speech, entities=len(found),
                           answered_from=tuple(eid for *_, eid in found))

    def _answer_timer(self, tool: str, args: dict[str, Any],
                      utterance: str) -> CallOutcome:
        """How long is left on a countdown, and whether one is running."""
        entity_ids = self._match_named("timer", utterance, args.get("name"))
        if not entity_ids:
            entity_ids = self._exposed_in("timer")
        running = []
        for eid in entity_ids:
            state = self.hass.states.get(eid)
            if state is None or state.state == "idle":
                continue
            left = state.attributes.get("remaining") or state.attributes.get("duration")
            name = state.attributes.get("friendly_name", eid)
            running.append(f"{name}: {left}" if left else name)
        if not running:
            return CallOutcome(tool, True, speech="אין טיימר פעיל",
                               entities=len(entity_ids),
                               answered_from=tuple(entity_ids))
        return CallOutcome(tool, True, speech=", ".join(running[:3]),
                           entities=len(entity_ids),
                           answered_from=tuple(entity_ids))

    @staticmethod
    def _say_which(utterance: str, named: list[str], total: int) -> str:
        """Answer a state-filtered question in the shape it was asked.

        Home Assistant's own Hebrew responses answer these three differently,
        and a household hears the difference: "האם האורות דולקים" wants yes or
        no, "אילו אורות דולקים" wants the list, "כמה אורות דולקים" wants the
        number. The tool and the entities are identical for all three - only
        the sentence says which answer was wanted.
        """
        text = normalise(utterance)
        if "כמה" in text:
            return str(len(named))
        if "אילו" in text or "איזה" in text:
            return ", ".join(named[:4]) if named else "אף אחד"
        # "האם כל האורות דולקים" is a different question from "האם האורות
        # דולקים": one asks about every device and the other about any, and
        # answering "כן" when two of five are on would be wrong.
        if "כל" in text:
            return "כן" if named and len(named) == total else (
                "לא, " + ", ".join(n for n in named[:3]) if named else "לא")
        if not named:
            return "לא"
        return "כן, " + ", ".join(named[:4])
