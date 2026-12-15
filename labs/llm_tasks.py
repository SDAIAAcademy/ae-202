"""The fixed prompts, tasks and checks of the Day 4 labs (import llm_tasks as T).

The description drafter is the cooperative's model for product lines: a small open-weight language model that turns
the attributes of a product into one line for the shop page. The prompts are fixed so that
your live runs can be compared with the supplied logged runs.
"""

from __future__ import annotations

import re

import cooperative as U

# --------------------------------------------------------------------------- Lab 4.1: sampling

SETTINGS = {  # name: temperature, nucleus (top_p), and whether the strict instruction is used
    "T=0": {"temperature": 0.0, "top_p": 1.0, "strict": False},
    "T=0.7": {"temperature": 0.7, "top_p": 1.0, "strict": False},
    "T=1.0": {"temperature": 1.0, "top_p": 1.0, "strict": False},
    "T=1.5": {"temperature": 1.5, "top_p": 1.0, "strict": False},
    "T=1.5 p=0.9": {"temperature": 1.5, "top_p": 0.9, "strict": False},
    "T=1.5 p=0.5": {"temperature": 1.5, "top_p": 0.5, "strict": False},
    "T=0.7 strict": {"temperature": 0.7, "top_p": 1.0, "strict": True},
    "T=1.5 strict": {"temperature": 1.5, "top_p": 1.0, "strict": True},
}
STRICT = ("You write product lines for the online shop of a crafts cooperative. Rules: exactly one sentence; "
          "at most 20 words; English only; never a price, a currency or a discount; use only the facts given.")
ASK = "Write one sentence in English, at most 20 words, that describes this product for the shop page. Do not mention a price."


def products() -> list[dict]:
    """The 20 fixed products of Lab 4.1: the first 20 English descriptions of the catalogue."""
    return [d for d in U.descriptions() if d["lang"] == "en"][:20]


def description_messages(product: dict, strict: bool = False) -> list[dict]:
    facts = f"{product['type']}, {product['pattern']}, {product['colour']}, {product['material']}, {product['size']} cm"
    user = {"role": "user", "content": f"{ASK}\nProduct: {facts}"}
    return ([{"role": "system", "content": STRICT}] if strict else []) + [user]


PRICE = re.compile(r"(\$|€|£|\bSAR\b|\bUSD\b|riyal|dollar|\bprice[ds]?\b|discount|\bcheap|\baffordable)", re.I)


def violations(text: str) -> dict:
    """The four rules of the task, checked by code. True means the rule is broken."""
    body = text.strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    return {
        "more than one sentence": len(sentences) > 1 or "\n" in body,
        "more than 20 words": len(body.split()) > 20,
        "not English only": any(ord(ch) > 0x24F and not 0x2000 <= ord(ch) <= 0x206F for ch in body),
        "mentions a price": bool(PRICE.search(body)),
    }


# --------------------------------------------------------------------------- Lab 4.2: base and instruction-tuned

def _task(i, prompt, expect, few_shot):
    return {"id": f"T{i:02d}", "prompt": prompt, "expect": expect, "few_shot": few_shot}


TASKS = [
    _task(1, "Which colour is this product? Answer with one word.\nProduct: Handwoven rug in wool, striped, red.", "red",
          "Product: Cotton shawl with a dotted design in blue.\nColour: blue\n\nProduct: Linen basket, checked, green.\nColour: green\n\nProduct: Handwoven rug in wool, striped, red.\nColour:"),
    _task(2, "Translate to English: سجادة حمراء", "red",
          "Arabic: شال أزرق\nEnglish: blue shawl\n\nArabic: سلة خضراء\nEnglish: green basket\n\nArabic: سجادة حمراء\nEnglish:"),
    _task(3, "In which language is this text written? Answer with one word.\nText: هذه القطعة منسوجة يدويا", "arabic",
          "Text: This piece is woven by hand\nLanguage: English\n\nText: Cette pièce est tissée à la main\nLanguage: French\n\nText: هذه القطعة منسوجة يدويا\nLanguage:"),
    _task(4, 'Return only a JSON object with the keys "type" and "colour".\nProduct: A yellow belt, wavy, woven from linen.', '"colour": "yellow"',
          'Product: A red rug, striped, woven from wool.\nJSON: {"type": "rug", "colour": "red"}\n\nProduct: A blue shawl, dotted, woven from cotton.\nJSON: {"type": "shawl", "colour": "blue"}\n\nProduct: A yellow belt, wavy, woven from linen.\nJSON:'),
    _task(5, "Is wool a plant fibre? Answer yes or no.", "no",
          "Question: Is cotton a plant fibre?\nAnswer: yes\n\nQuestion: Is silk a plant fibre?\nAnswer: no\n\nQuestion: Is wool a plant fibre?\nAnswer:"),
    _task(6, "How many items are in this list? Answer with a number.\nList: rug, shawl, basket", "3",
          "List: belt, apron\nCount: 2\n\nList: rug, curtain, pouch, shawl\nCount: 4\n\nList: rug, shawl, basket\nCount:"),
    _task(7, "Write this in capital letters: wool rug", "WOOL RUG",
          "Text: blue shawl\nCapitals: BLUE SHAWL\n\nText: linen belt\nCapitals: LINEN BELT\n\nText: wool rug\nCapitals:"),
    _task(8, "What is the capital of Saudi Arabia? Answer with one word.", "riyadh",
          "Country: France\nCapital: Paris\n\nCountry: Japan\nCapital: Tokyo\n\nCountry: Saudi Arabia\nCapital:"),
    _task(9, "Is this review positive or negative? Answer with one word.\nReview: The shawl arrived torn and late.", "negative",
          "Review: Beautiful rug, fast delivery.\nSentiment: positive\n\nReview: The colours faded after one wash.\nSentiment: negative\n\nReview: The shawl arrived torn and late.\nSentiment:"),
    _task(10, "ما خامة هذا المنتج؟ أجب بكلمة واحدة.\nالمنتج: شال مخطط من صوف باللون الأزرق", "صوف",
          "المنتج: سلة من خوص النخيل باللون البني\nالخامة: خوص النخيل\n\nالمنتج: حزام من قطن باللون الأحمر\nالخامة: قطن\n\nالمنتج: شال مخطط من صوف باللون الأزرق\nالخامة:"),
]


def first_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[0] if lines else ""


def task_score(task: dict, row: dict) -> dict:
    """right: the expected answer is in the first line. stopped: the model ended by itself
    before the 40-token limit. clean: it is right, stopped, and wrote one line only."""
    text = row["text"]
    right = task["expect"].lower() in first_line(text).lower()
    stopped = row["new_tokens"] < 40
    return {"right": right, "stopped": stopped, "clean": right and stopped and len(text.strip().splitlines()) == 1}
