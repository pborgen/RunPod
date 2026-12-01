"""Persona prompts for RealVisXL. Stdlib only, so --dry-run needs no GPU venv.

The Windows scripts in imagegen/ are unchanged. This catalog is what
runpod/gen_faces.py renders.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Person:
    name: str
    description: str
    seed: int


@dataclass(frozen=True)
class FaceSet:
    key: str
    folder: str
    columns: int
    base: str
    negative: str
    people: tuple[Person, ...]
    label_prefix_strip: str = ""

    def output_dir(self) -> Path:
        return ROOT / self.folder

    def selected(self, only: str) -> tuple[Person, ...]:
        if not only:
            return self.people
        want = {part.strip() for part in only.split(",") if part.strip()}
        picked = tuple(person for person in self.people if person.name in want)
        missing = want - {person.name for person in picked}
        if missing:
            names = ", ".join(sorted(missing))
            raise SystemExit(f"unknown name(s) for {self.key}: {names}")
        return picked


_FACES_BASE = (
    "head and shoulders photo, facing camera, looking into lens, neutral expression, mouth closed, "
    "soft studio light, plain light grey backdrop, centered, natural skin texture, 85mm"
)
_FACES_NEG = (
    "open mouth, teeth, smiling with teeth, tilted head, profile, side view, hands, text, watermark, logo, "
    "sunglasses, hat, cartoon, 3d render, painting, blurry, deformed, extra fingers, cropped head, busy background"
)
_CLOSE_BASE = (
    "medium close-up portrait, head and shoulders and upper chest, generous headroom above the head, facing camera, looking into lens, "
    "warm friendly slight closed-mouth smile, soft even studio light, plain seamless solid backdrop, centered, natural skin texture, 50mm"
)
_CLOSE_NEG = (
    "open mouth, teeth, laughing, tilted head, profile, hands, text, watermark, logo, sunglasses, hat, cartoon, 3d render, painting, "
    "blurry, deformed, cropped head, cut off hair, close-up face only, busy background, gradient background, white clothing, grey clothing"
)
_PRIYA_NEG = (
    "open mouth, teeth, laughing, tilted head, profile, hands, text, watermark, logo, sunglasses, hat, cartoon, 3d render, painting, "
    "blurry, deformed, cropped head, cut off hair, close-up face only, busy background, gradient background, white clothing, light background, pale backdrop"
)

FACE_SETS: dict[str, FaceSet] = {
    "faces": FaceSet(
        key="faces",
        folder="persona/faces",
        columns=4,
        base=_FACES_BASE,
        negative=_FACES_NEG,
        people=(
            Person("maya", "a 34 year old woman, warm brown skin, shoulder length dark curly hair, wearing a simple navy crew neck sweater", 1101),
            Person("walter", "a 64 year old man, short grey hair, neatly trimmed grey beard, light skin, wearing a charcoal blazer over an open collar white shirt", 2202),
            Person("kai", "a 24 year old east asian man, modern textured black hair, clean shaven, wearing a plain black t-shirt, content creator", 3303),
            Person("elena", "a 45 year old hispanic woman, dark hair pulled back, small gold stud earrings, wearing a cream blouse, news anchor look", 4404),
        ),
    ),
    "faces2": FaceSet(
        key="faces2",
        folder="persona/faces2",
        columns=4,
        base=_CLOSE_BASE,
        negative=_CLOSE_NEG,
        people=(
            Person("jordan_a", "a 32 year old black woman with natural hair in a high puff, deep emerald green blouse, warm off-white backdrop", 5101),
            Person("jordan_b", "a 32 year old black woman with natural hair in a high puff, deep emerald green blouse, warm off-white backdrop", 5102),
            Person("sam_a", "a 41 year old white man with short light brown hair and light stubble, navy blue henley shirt, pale peach backdrop", 6201),
            Person("sam_b", "a 41 year old white man with short light brown hair and light stubble, navy blue henley shirt, pale peach backdrop", 6202),
            Person("priya_a", "a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, pale blue backdrop", 7301),
            Person("priya_b", "a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, pale blue backdrop", 7302),
            Person("marcus_a", "a 55 year old man with salt and pepper short hair and short beard, burgundy crewneck sweater, deep teal backdrop", 8401),
            Person("marcus_b", "a 55 year old man with salt and pepper short hair and short beard, burgundy crewneck sweater, deep teal backdrop", 8402),
        ),
    ),
    "priya": FaceSet(
        key="priya",
        folder="persona/faces3",
        columns=3,
        base=_CLOSE_BASE,
        negative=_PRIYA_NEG,
        label_prefix_strip="priya_",
        people=(
            Person("priya_charcoal_7302", "a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain dark charcoal backdrop", 7302),
            Person("priya_charcoal_7303", "a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain dark charcoal backdrop", 7303),
            Person("priya_forest_7302", "a 28 year old south asian woman with long dark hair, mustard yellow knit sweater, plain deep forest green backdrop", 7302),
        ),
    ),
}


def resolve_sets(which: str) -> tuple[FaceSet, ...]:
    if which == "all":
        return tuple(FACE_SETS[key] for key in ("faces", "faces2", "priya"))
    try:
        return (FACE_SETS[which],)
    except KeyError:
        known = ", ".join(("faces", "faces2", "priya", "all"))
        raise SystemExit(f"unknown set {which!r} (expected {known})") from None


def print_plan(which: str, only: str) -> None:
    for face_set in resolve_sets(which):
        people = face_set.selected(only)
        print(f"set={face_set.key} dir={face_set.output_dir()} count={len(people)}")
        for person in people:
            print(f"  {person.name} seed={person.seed} file={face_set.output_dir() / (person.name + '.png')}")
        print(f"  contact_sheet={face_set.output_dir() / 'contact_sheet.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate persona faces with RealVisXL. --dry-run and --list do not load the model.")
    parser.add_argument("--set", default="faces", choices=["faces", "faces2", "priya", "all"])
    parser.add_argument("--only", default="", help="comma-separated names inside the set")
    parser.add_argument("--list", action="store_true", help="list set names and people")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.list:
        for key, face_set in FACE_SETS.items():
            names = ", ".join(person.name for person in face_set.people)
            print(f"{key}: {names}")
        return
    print_plan(args.set, args.only)


if __name__ == "__main__":
    main()
