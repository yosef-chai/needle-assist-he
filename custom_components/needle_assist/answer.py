"""The Hebrew a state question is answered with.

Kept apart from :mod:`executor` for the reason :mod:`reply` is: nothing here
needs Home Assistant, so the wording can be tested on its own.

The shapes follow Home Assistant's own Hebrew responses
(`responses/he/HassGetState.yaml`, `HassClimateGetTemperature.yaml`):
"‎{name} כרגע {state}" for "what is it doing", "כן" or "לא, {state}" for a
yes-or-no question, and "ב{area} {n} מעלות" for a temperature. Before this the
executor answered every one of them the same way, and the household's log
shows what that sounded like: "מה הטמפרטורה בסלון" got "לא, מזגן סלון" and
"מה מצב השואב" got "לא, שואב רובוטי".
"""

from __future__ import annotations

import re
from typing import Final

from .hebrew_text import normalise

#: Home Assistant's own Hebrew state names (`components/<domain>/translations/
#: he.json`, `entity_component._.state`), with one change: a light that is on
#: is דלוק, which is how anyone says it, where the translation says מופעל.
_STATES: Final[dict[str, dict[str, str]]] = {
    "light": {"on": "דלוק", "off": "כבוי"},
    "vacuum": {"cleaning": "מנקה", "docked": "בתחנת עגינה", "error": "בשגיאה",
               "idle": "במצב סרק", "off": "כבוי", "on": "מופעל",
               "paused": "מושהה", "returning": "חוזר לתחנת עגינה"},
    "climate": {"auto": "על אוטומטי", "cool": "על קירור", "dry": "על ייבוש",
                "fan_only": "על מאוורר בלבד", "heat": "על חימום",
                "heat_cool": "על חימום וקירור", "off": "כבוי"},
    "media_player": {"buffering": "טוען", "idle": "במצב סרק", "off": "כבוי",
                     "on": "מופעל", "paused": "מושהה", "playing": "מנגן",
                     "standby": "בהמתנה"},
    "cover": {"closed": "סגור", "closing": "נסגר", "open": "פתוח",
              "opening": "נפתח", "stopped": "עצר"},
    "lock": {"jammed": "תקוע", "locked": "נעול", "locking": "ננעל",
             "open": "פתוח", "opening": "נפתח", "unlocked": "לא נעול",
             "unlocking": "נפתח"},
    "valve": {"closed": "סגור", "closing": "נסגר", "open": "פתוח",
              "opening": "נפתח"},
    "timer": {"active": "פעיל", "idle": "לא פעיל", "paused": "מושהה"},
}
_ON_OFF: Final = {"on": "מופעל", "off": "כבוי"}
_COMMON: Final = {"unavailable": "לא זמין", "unknown": "לא ידוע"}

#: binary_sensor speaks per device class, as Home Assistant's translation does.
_BINARY: Final[dict[str, tuple[str, str]]] = {
    "door": ("פתוח", "סגור"), "window": ("פתוח", "סגור"),
    "garage_door": ("פתוח", "סגור"), "opening": ("פתוח", "סגור"),
    "motion": ("זוהתה תנועה", "אין תנועה"),
    "occupancy": ("יש נוכחות", "אין נוכחות"),
    "presence": ("בבית", "לא בבית"), "moisture": ("רטוב", "יבש"),
    "smoke": ("זוהה עשן", "אין עשן"), "gas": ("זוהה גז", "אין גז"),
    "lock": ("לא נעול", "נעול"), "plug": ("מחובר", "מנותק"),
    "connectivity": ("מחובר", "מנותק"), "battery": ("נמוכה", "תקינה"),
}


def state_word(domain: str, state: str, device_class: str | None = None) -> str:
    """The Hebrew for one entity's state, as a household would say it."""
    if state in _COMMON:
        return _COMMON[state]
    if domain == "binary_sensor" and device_class in _BINARY and state in (
            "on", "off"):
        on, off = _BINARY[device_class]
        return on if state == "on" else off
    return _STATES.get(domain, _ON_OFF).get(state, _ON_OFF.get(state, state))


#: Which states answer "yes" to the state word a question names. `on` is any
#: state that is doing something, which is what "דלוק" or "פועל" asks.
_ACTIVE: Final = frozenset(("on", "open", "opening", "unlocked", "playing",
                            "cleaning", "active", "home", "heat", "cool",
                            "heat_cool", "auto", "dry", "fan_only", "buffering",
                            "returning"))
_MATCHES: Final[dict[str, frozenset[str]]] = {
    "on": _ACTIVE,
    "open": frozenset(("open", "opening", "unlocked")),
    "closed": frozenset(("closed", "closing", "locked")),
    "locked": frozenset(("locked",)),
    "unlocked": frozenset(("unlocked", "open", "opening")),
}


def is_active(state: str) -> bool:
    """Is a device in this state doing something."""
    return state in _ACTIVE


def matches(asked: str, state: str) -> bool:
    """Does an entity in ``state`` answer yes to a question naming ``asked``."""
    if state in _COMMON:
        return False
    if asked == "off":
        return state not in _ACTIVE
    return state in _MATCHES.get(asked, frozenset((asked,)))


def answer_yes_no(asked: str, entities: list[tuple[str, str, str]],
                  every: bool) -> str:
    """"כן" or "לא", for a question naming a state.

    ``entities`` is ``(name, raw state, spoken state)``. One entity answers the
    way Home Assistant does - "כן", or "לא, כבוי" - so the person hears what
    it is instead. Several answer about any of them, or about all of them when
    ``every``, and name the ones that decide it.
    """
    hit = [e for e in entities if matches(asked, e[1])]
    if len(entities) == 1:
        name, raw, spoken = entities[0]
        if raw in _COMMON:
            # Neither yes nor no: "לא, לא ידוע" says no and then takes it back.
            return f"המצב של {name} {spoken}"
        return "כן" if hit else f"לא, {spoken}"
    if every:
        missed = [e[0] for e in entities if e not in hit]
        return "כן" if not missed else "לא, " + _names(missed) + " לא"
    return "כן, " + _names([e[0] for e in hit]) if hit else "לא"


#: "On" said of several devices at once, per domain: lights are lit.
_ON_WORDS: Final = {"light": ("דלוק", "דלוקים")}


def describe(entities: list[tuple[str, str, str]], domain: str = "") -> str:
    """"What is it doing", as Home Assistant says it: "‎X כרגע Y"."""
    if len(entities) == 1:
        name, _raw, spoken = entities[0]
        return f"{name} כרגע {spoken}"
    one, many = _ON_WORDS.get(domain, ("פועל", "פועלים"))
    active = [e[0] for e in entities if is_active(e[1])]
    if not active:
        return "הכל כבוי"
    if len(active) == len(entities):
        return f"הכל {one}"
    return f"{many}: {_names(active)}"


def _names(names: list[str]) -> str:
    """Up to four names the way Home Assistant joins them, "א, ב וג"."""
    if len(names) > 4:
        return ", ".join(names[:3]) + f" ועוד {len(names) - 3}"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " ו" + names[-1]


# -- readings ---------------------------------------------------------------

#: A question about a number rather than a state. Speech-to-text's מהלות is
#: here for the same reason it is in the router's climate nouns.
_TEMPERATURE: Final = re.compile(normalise(
    r"טמפ|מעלות|מהלות|כמה חם|כמה קר|חם בבית|קר בבית|מדחום"))
_HUMIDITY: Final = re.compile(normalise(r"לחות"))

#: Temperature sensors that measure a machine rather than a room. The
#: household's own "חימום מים בגז טמפרטורה" sits in the hall at 31 degrees,
#: and that is not what "מה הטמפרטורה בהול" asks.
_NOT_A_ROOM: Final = re.compile(normalise(
    r"מים|דוד|גז|מקרר|מקפיא|תנור|מעבד|מחשב|שרת|סוללה|מנוע|בריכה|"
    r"cpu|gpu|battery|water|boiler|fridge|freezer|server"))


def asks_reading(utterance: str) -> str | None:
    """``"temperature"`` or ``"humidity"`` when that is what is asked."""
    text = normalise(utterance)
    if _HUMIDITY.search(text):
        return "humidity"
    if _TEMPERATURE.search(text):
        return "temperature"
    return None


def measures_a_room(name: str) -> bool:
    """Is a sensor with this name about the room it stands in."""
    return _NOT_A_ROOM.search(normalise(name)) is None


def number(value: float) -> str:
    """A reading as it is said: no trailing ".0", one decimal at most."""
    rounded = round(value, 1)
    return str(int(rounded)) if rounded == int(rounded) else f"{rounded}"


def outdoor_humidity(value: float) -> str:
    """"הלחות בחוץ 92 אחוז"."""
    return f"הלחות בחוץ {number(value)} אחוז"


def reading(kind: str, value: float, area: str | None) -> str:
    """"בסלון 26 מעלות", "הלחות בסלון 58 אחוז"."""
    if kind == "humidity":
        return (f"הלחות ב{area} {number(value)} אחוז" if area
                else f"הלחות {number(value)} אחוז")
    return (f"ב{area} {number(value)} מעלות" if area
            else f"הטמפרטורה היא {number(value)} מעלות")


# -- countdowns -------------------------------------------------------------

def duration(hours: int = 0, minutes: int = 0, seconds: int = 0) -> str:
    """"שעה ו-10 דקות", counted the way Hebrew counts."""
    parts = []
    for value, one, two, many in ((hours, "שעה", "שעתיים", "שעות"),
                                  (minutes, "דקה", "שתי דקות", "דקות"),
                                  (seconds, "שנייה", "שתי שניות", "שניות")):
        if value == 1:
            parts.append(one)
        elif value == 2:
            parts.append(two)
        elif value:
            parts.append(f"{value} {many}")
    if not parts:
        return "פחות משנייה"
    return " ו".join(parts) if len(parts) == 2 else ", ".join(parts)


_TIMER_DONE: Final = {
    "timer_cancel": "הטיימר בוטל", "timer_pause": "הטיימר הושהה",
    "timer_resume": "הטיימר ממשיך", "timer_add": "הוספתי לטיימר",
    "timer_less": "הורדתי מהטיימר",
}


def timer_done(tool: str, length: dict[str, int]) -> str:
    """What to say once a voice timer did what it was asked."""
    if tool == "timer_start":
        return f"טיימר ל{duration(**length)} הופעל"
    said = _TIMER_DONE.get(tool, "בוצע")
    if tool in ("timer_add", "timer_less") and length:
        said += f" {duration(**length)}"
    return said


def timers_left(timers: list[dict[str, object]]) -> str:
    """`HassTimerStatus`'s speech slots, said."""
    if not timers:
        return "אין טיימר פעיל"
    spoken = []
    for timer in timers[:3]:
        left = duration(int(timer.get("hours_left") or 0),  # type: ignore[call-overload]
                        int(timer.get("minutes_left") or 0),  # type: ignore[call-overload]
                        int(timer.get("seconds_left") or 0))  # type: ignore[call-overload]
        name = timer.get("name")
        paused = "" if timer.get("is_active", True) else " (מושהה)"
        spoken.append(f"{name}: נשארו {left}{paused}" if name
                      else f"נשארו {left}{paused}")
    return ", ".join(spoken)
