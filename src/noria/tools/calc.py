"""Exact answers from code for arithmetic, percentages, unit conversions and dates: "what's 18% of 2340",
"72 fahrenheit in celsius", "how many days until March 3", "what day is christmas". A small model guesses at
these; here a parser and a safe evaluator (numbers and + - * / ^ only, no names, no calls) give the answer.
Anything the patterns do not fully parse returns None and goes to the model as before.
"""

import ast
from datetime import date, datetime, timedelta
import math
import operator
import re

_LEAD = (r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me\s+)?)?"
         r"(?:what(?:'s|s|\s+is|\s+are)|how\s+much\s+is|calculate|compute|work\s+out|tell\s+me|solve|convert)?\s*")
_END = r"\s*(?:please|for\s+me)?\W*$"

# -- numbers -----------------------------------------------------------------------------------------------------

def number_text(value: float) -> str:
    """12345.678 -> "12,345.68"; 0.000123 -> "0.000123"; whole numbers without decimals."""
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return "undefined"
    if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
        return f"{int(round(value)):,}"
    if abs(value) >= 1:
        text = f"{value:,.4f}".rstrip("0").rstrip(".")
    else:
        text = f"{value:.6g}"
    return text


_WORD_OPS = ((r"\bmultiplied\s+by\b|\btimes\b|\bx\b|×", "*"), (r"\bdivided\s+by\b|\bover\b|÷", "/"),
             (r"\bplus\b|\band\b", "+"), (r"\bminus\b|\bless\b", "-"), (r"\bto\s+the\s+power\s+of\b|\braised\s+to\b", "**"),
             (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"), (r"\^", "**"))
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("not arithmetic")


def arithmetic(expression: str) -> float | None:
    """The value of "12 times 7", "(3+4)*2", "square root of 144", "2^10"; None for anything else."""
    text = " ".join(expression.casefold().replace(",", "").split())
    text = re.sub(r"\bthe\s+square\s+root\s+of\s+|\bsquare\s+root\s+of\s+|\bsqrt\s+of\s+", "sqrt ", text)
    for pattern, symbol in _WORD_OPS:
        text = re.sub(pattern, f" {symbol} ", text)
    text = re.sub(r"sqrt\s+(\d+(?:\.\d+)?|\([^)]*\))", r"sqrt(\1)", text)
    if not re.fullmatch(r"[\d.\s+\-*/()%sqrt]+", text) or not re.search(r"[+\-*/%]|sqrt", text.replace("**", "*")):
        return None
    if not re.search(r"\d", text):
        return None
    try:
        value = _eval(ast.parse(text, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return float(value)


# -- units -------------------------------------------------------------------------------------------------------
# unit -> (dimension, factor to the base unit). Temperature is handled apart.
_UNITS = {}
for _names, _dim, _factor in (
        (("m", "meter", "meters", "metre", "metres"), "length", 1.0),
        (("km", "kilometer", "kilometers", "kilometre", "kilometres", "kms"), "length", 1000.0),
        (("cm", "centimeter", "centimeters", "centimetre", "centimetres"), "length", .01),
        (("mm", "millimeter", "millimeters", "millimetre", "millimetres"), "length", .001),
        (("mi", "mile", "miles"), "length", 1609.344), (("ft", "foot", "feet"), "length", .3048),
        (("in", "inch", "inches"), "length", .0254), (("yd", "yard", "yards"), "length", .9144),
        (("kg", "kilogram", "kilograms", "kilo", "kilos", "kgs"), "mass", 1.0),
        (("g", "gram", "grams"), "mass", .001), (("mg", "milligram", "milligrams"), "mass", 1e-6),
        (("lb", "lbs", "pound", "pounds"), "mass", .45359237), (("oz", "ounce", "ounces"), "mass", .028349523125),
        (("st", "stone", "stones"), "mass", 6.35029318), (("ton", "tons", "tonne", "tonnes"), "mass", 1000.0),
        (("l", "liter", "liters", "litre", "litres"), "volume", 1.0),
        (("ml", "milliliter", "milliliters", "millilitre", "millilitres"), "volume", .001),
        (("gal", "gallon", "gallons"), "volume", 3.785411784), (("cup", "cups"), "volume", .2365882365),
        (("tbsp", "tablespoon", "tablespoons"), "volume", .01478676478125),
        (("tsp", "teaspoon", "teaspoons"), "volume", .00492892159375),
        (("fl oz", "fluid ounce", "fluid ounces"), "volume", .0295735295625),
        (("km/h", "kmh", "kph", "kilometers per hour", "kilometres per hour"), "speed", 1 / 3.6),
        (("mph", "miles per hour"), "speed", .44704), (("m/s", "meters per second", "metres per second"), "speed", 1.0),
        (("kb", "kilobyte", "kilobytes"), "data", 1e3), (("mb", "megabyte", "megabytes"), "data", 1e6),
        (("gb", "gigabyte", "gigabytes"), "data", 1e9), (("tb", "terabyte", "terabytes"), "data", 1e12),
        (("byte", "bytes"), "data", 1.0),
        (("sec", "secs", "second", "seconds"), "time", 1.0), (("min", "mins", "minute", "minutes"), "time", 60.0),
        (("hr", "hrs", "hour", "hours"), "time", 3600.0), (("day", "days"), "time", 86400.0),
        (("week", "weeks"), "time", 604800.0), (("year", "years"), "time", 31557600.0),
        (("acre", "acres"), "area", 4046.8564224), (("hectare", "hectares", "ha"), "area", 10000.0),
        (("sq m", "square meter", "square meters", "square metre", "square metres"), "area", 1.0),
        (("sq ft", "square foot", "square feet"), "area", .09290304)):
    for _name in _names:
        _UNITS[_name] = (_dim, _factor, _names[-1] if not _names[-1].endswith("s") or len(_names) < 2 else _names[-1])
_TEMPS = {"c": "c", "celsius": "c", "centigrade": "c", "degrees celsius": "c", "°c": "c",
          "f": "f", "fahrenheit": "f", "degrees fahrenheit": "f", "°f": "f", "k": "k", "kelvin": "k"}
_TEMP_NAMES = {"c": "Celsius", "f": "Fahrenheit", "k": "Kelvin"}
_UNIT_WORDS = "|".join(sorted((re.escape(u) for u in {*_UNITS, *_TEMPS}), key=len, reverse=True))
_CONVERT = (
    re.compile(_LEAD + r"(?P<n>-?[\d,]*\.?\d+)\s*(?:degrees?\s+)?(?P<a>" + _UNIT_WORDS + r")\s+(?:to|in|into|as)\s+"
               r"(?:degrees?\s+)?(?P<b>" + _UNIT_WORDS + r")" + _END, re.I),
    re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?how\s+many\s+(?P<b>" + _UNIT_WORDS + r")\s+(?:are\s+)?(?:in|is|are)\s+"
               r"(?:a\s+|an\s+|one\s+)?(?P<n>-?[\d,]*\.?\d+)?\s*(?P<a>" + _UNIT_WORDS + r")" + _END, re.I),
)


def _unit_name(unit: str, value: float) -> str:
    unit = unit.casefold()
    if unit in _TEMPS:
        return f"degrees {_TEMP_NAMES[_TEMPS[unit]]}"
    names = {"km/h": "kilometers per hour", "kmh": "kilometers per hour", "kph": "kilometers per hour",
             "mph": "miles per hour", "m/s": "meters per second", "ft": "feet", "in": "inches", "lb": "pounds",
             "lbs": "pounds", "kg": "kilograms", "kgs": "kilograms", "g": "grams", "mg": "milligrams", "km": "kilometers",
             "m": "meters", "cm": "centimeters", "mm": "millimeters", "mi": "miles", "yd": "yards", "oz": "ounces",
             "l": "liters", "ml": "milliliters", "gal": "gallons", "tbsp": "tablespoons", "tsp": "teaspoons",
             "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes", "tb": "terabytes", "st": "stone",
             "sec": "seconds", "secs": "seconds", "min": "minutes", "mins": "minutes", "hr": "hours", "hrs": "hours",
             "ha": "hectares", "sq m": "square meters", "sq ft": "square feet"}
    name = names.get(unit, unit)
    if abs(value - 1) < 1e-12 and name.endswith("s") and name not in {"stone", "degrees"}:
        name = {"feet": "foot", "inches": "inch"}.get(name, name[:-1])
    return name


def convert(text: str) -> str | None:
    for pattern in _CONVERT:
        match = pattern.match(" ".join(text.split()))
        if not match:
            continue
        a, b = match.group("a").casefold(), match.group("b").casefold()
        value = float((match.group("n") or "1").replace(",", ""))
        if a in _TEMPS and b in _TEMPS:
            x, y = _TEMPS[a], _TEMPS[b]
            celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[x]
            out = {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[y]
            out = round(out, 2)
        elif a in _UNITS and b in _UNITS and _UNITS[a][0] == _UNITS[b][0]:
            out = value * _UNITS[a][1] / _UNITS[b][1]
        else:
            return None
        return f"{number_text(value)} {_unit_name(a, value)} is {number_text(round(out, 6))} {_unit_name(b, out)}."
    return None


# -- percentages --------------------------------------------------------------------------------------------------
_NUM = r"(-?[\d,]*\.?\d+)"
_PERCENT_OF = re.compile(_LEAD + _NUM + r"\s*(?:%|percent|per\s+cent)\s+of\s+" + _NUM + _END, re.I)
_WHAT_PERCENT = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:what(?:'s|\s+is)\s+)?" + _NUM +
                           r"\s+(?:is\s+)?(?:as\s+)?(?:what|a)\s+(?:percent(?:age)?|per\s+cent)\s+of\s+" + _NUM + _END, re.I)
_CHANGE = re.compile(_LEAD + _NUM + r"\s+(?P<way>plus|minus|increased\s+by|decreased\s+by|with|less|off)\s+" + _NUM +
                     r"\s*(?:%|percent|per\s+cent)(?:\s+off)?" + _END, re.I)


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def percentage(text: str) -> str | None:
    text = " ".join(text.split())
    match = _PERCENT_OF.match(text)
    if match:
        p, whole = _num(match.group(1)), _num(match.group(2))
        return f"{number_text(p)}% of {number_text(whole)} is {number_text(round(p * whole / 100, 6))}."
    match = _WHAT_PERCENT.match(text)
    if match:
        part, whole = _num(match.group(1)), _num(match.group(2))
        if whole == 0:
            return None
        return f"{number_text(part)} is {number_text(round(part / whole * 100, 4))}% of {number_text(whole)}."
    match = _CHANGE.match(text)
    if match:
        base, p = _num(match.group(1)), _num(match.group(3))
        down = re.match(r"minus|decreased|less|off", match.group("way"), re.I) or text.casefold().rstrip(" ?.!").endswith("off")
        value = base * (1 - p / 100) if down else base * (1 + p / 100)
        return f"{number_text(base)} {'minus' if down else 'plus'} {number_text(p)}% is {number_text(round(value, 6))}."
    return None


# -- dates -------------------------------------------------------------------------------------------------------
_MONTHS = {name: index for index, names in enumerate((
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",), ("jun", "june"),
    ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
    ("dec", "december")), 1) for name in names}
_HOLIDAYS = {"christmas": (12, 25), "christmas day": (12, 25), "christmas eve": (12, 24), "new year": (1, 1),
             "new years": (1, 1), "new year's": (1, 1), "new year's day": (1, 1), "new years day": (1, 1),
             "new year's eve": (12, 31), "new years eve": (12, 31), "halloween": (10, 31),
             "valentine's day": (2, 14), "valentines day": (2, 14)}
_MONTH_WORDS = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE = (r"(?:(?P<h>" + "|".join(re.escape(h) for h in sorted(_HOLIDAYS, key=len, reverse=True)) + r")|"
         r"(?P<m1>" + _MONTH_WORDS + r")\.?\s+(?P<d1>\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(?P<y1>\d{4}))?|"
         r"(?:the\s+)?(?P<d2>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>" + _MONTH_WORDS + r")(?:,?\s+(?P<y2>\d{4}))?)")
_DAYS_UNTIL = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:how\s+many\s+(?P<unit>days|weeks)\s+(?:are\s+(?:there\s+|left\s+)?)?"
                         r"(?:left\s+)?(?:until|till|til|to|before)|how\s+long\s+(?:is\s+it\s+)?(?:until|till|to|before))\s+"
                         + _DATE + _END, re.I)
_WEEKDAY = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?what\s+day\s+(?:of\s+the\s+week\s+)?(?:is|was|will\s+be|falls\s+on)\s+"
                      + _DATE + r"(?:\s+(?:on|fall\s+on|be))?" + _END, re.I)
_IN_DAYS = re.compile(r"^\W*(?:(?:hey\s+)?noria\W+)?what(?:'s|\s+is|\s+will\s+be)?\s+(?:the\s+)?(?:date|day)\s+"
                      r"(?:(?:will\s+it\s+be|is\s+it|will\s+it\s+be\s+on|it\s+will\s+be)\s+)?(?:in\s+(?P<n>\d+)\s+(?P<u>days?|weeks?)|(?P<n2>\d+)\s+(?P<u2>days?|weeks?)\s+"
                      r"from\s+(?:now|today))" + _END, re.I)


def _target(match, today: date) -> date | None:
    groups = match.groupdict()
    if groups.get("h"):
        month, day = _HOLIDAYS[groups["h"].casefold()]
        year = None
    else:
        month = _MONTHS.get((groups.get("m1") or groups.get("m2") or "").casefold())
        day = int(groups.get("d1") or groups.get("d2") or 0)
        year = groups.get("y1") or groups.get("y2")
    if not month or not day:
        return None
    try:
        when = date(int(year) if year else today.year, month, day)
    except ValueError:
        return None
    if not year and when < today:
        when = date(today.year + 1, month, day)
    return when


def dates(text: str, now: datetime) -> str | None:
    text = " ".join(text.replace("’", "'").split())
    today = now.date()
    match = _DAYS_UNTIL.match(text)
    if match:
        when = _target(match, today)
        if when is None:
            return None
        days = (when - today).days
        named = when.strftime("%A %d %B %Y").replace(" 0", " ")
        if days == 0:
            return f"That's today, {named}."
        if days < 0:
            return f"That was {-days} days ago, on {named}."
        if (match.group("unit") or "").casefold() == "weeks":
            return f"{number_text(round(days / 7, 1))} weeks ({days} days) until {named}."
        return f"{days} day{'s' if days != 1 else ''} until {named}."
    match = _WEEKDAY.match(text)
    if match:
        when = _target(match, today)
        return None if when is None else f"{when.strftime('%d %B %Y').lstrip('0')} is a {when.strftime('%A')}."
    match = _IN_DAYS.match(text)
    if match:
        count = int(match.group("n") or match.group("n2"))
        unit = (match.group("u") or match.group("u2")).casefold()
        if count > 100000:
            return None
        when = today + timedelta(days=count * (7 if unit.startswith("week") else 1))
        return f"In {count} {unit}, it will be {when.strftime('%A %d %B %Y').replace(' 0', ' ')}."
    return None


# -- the route ---------------------------------------------------------------------------------------------------
_ARITHMETIC = re.compile(_LEAD + r"(?P<e>[\d(][\d\s.,+\-*/x×÷^()%]*?[\d)]|.*?\d.*?)" + _END, re.I)


def calc_answer(text: str, now: datetime) -> str | None:
    """The exact answer when the words are a calculation, a conversion, a percentage or a date question."""
    text = " ".join(text.replace("’", "'").split())
    for answer in (percentage(text), convert(text), dates(text, now)):
        if answer:
            return answer
    match = _ARITHMETIC.match(text)
    if match and re.match(_LEAD, text) and re.match(r"^\W*(?:(?:hey\s+)?noria\W+)?(?:please\s+)?(?:(?:can|could|would)\s+"
                                                     r"you\s+)?(?:whats?|how\s+much|calculate|compute|work\s+out|tell\s+me|"
                                                     r"solve|\d|\()", text, re.I):
        expression = match.group("e")
        value = arithmetic(expression)
        if value is not None:
            shown = re.sub(r"\s+", " ", expression).strip()
            return f"{shown} = {number_text(round(value, 10))}."
    return None
