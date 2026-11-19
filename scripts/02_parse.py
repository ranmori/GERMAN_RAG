"""Step 2: turn the law XML into one clean record per paragraph (§).

Why one record per §: the § IS the citation unit. A German HR question is
answered by "ArbZG § 3", so retrieval should return exactly that object --
no more (irrelevant neighbours) and no less (half a rule).

The one subtlety is internal structure. German law cites down to
"§ 7 Abs. 1 Nr. 3": Absatz and Nummer. In the XML:
  (1), (2)   Absatz  -- plain text at the start of each <P>
  <DT>1.</DT> Nummer  -- marker, with the text in the following <DD>
  and these nest: 1. -> a) b) c)
If we flattened the markers away, the model could still find the right rule
but could not cite it precisely. So we render them, indented by depth.
"""
import json                              # to write one JSON object per line (JSONL)
import re                                # regexes, used by tidy() for whitespace cleanup
import xml.etree.ElementTree as ET       # stdlib XML parser; enough for these well-formed files
from pathlib import Path                 # OS-independent paths

ROOT = Path(__file__).resolve().parent.parent   # project root, two levels up from this file
RAW = ROOT / "data" / "raw"                     # where step 1 put the extracted XML
OUT = ROOT / "data" / "chunks.jsonl"            # the single output file step 3 embeds

# EStG is the whole income tax act (239 sections). We only want the one
# section on night/Sunday/holiday premiums. Everything else is noise that
# would pollute retrieval.
# Shape: law abbreviation -> set of § labels to keep. A law absent from this
# dict is kept in full.
ONLY_SECTIONS = {"EStG": {"§ 3b"}}


def render_list(dl: ET.Element, depth: int) -> str:
    """Render a <DL> as indented 'marker text' lines."""
    indent = "    " * (depth + 1)   # four spaces per nesting level; depth+1 so a top-level list already sits under its Absatz
    out = ["\n"]                    # start on a fresh line, so the first marker is not glued to the preceding sentence
    for child in dl:                # a <DL> alternates <DT> (the marker) and <DD> (its content)
        if child.tag == "DT":       # the marker itself, e.g. "1." or "a)"
            # itertext() walks nested tags too, so markup inside the marker does
            # not lose characters; the trailing space separates it from the body.
            out.append(indent + "".join(child.itertext()).strip() + " ")
        elif child.tag == "DD":     # the body belonging to the marker above
            # Recurse one level deeper, so a nested a)/b)/c) list indents further.
            out.append(flatten(child, depth + 1).strip() + "\n")
    return "".join(out)             # one string; joining a list beats repeated += in a loop


def flatten(el: ET.Element, depth: int = 0) -> str:
    """Recursively turn mixed XML content into plain text.

    Mixed content means text can sit both inside a tag (.text) and after a
    closing tag (.tail) -- forgetting .tail silently drops words, which is a
    classic XML-parsing bug. Hence both are collected here.
    """
    out = [el.text or ""]           # text directly inside this element, before any child tag ("" when None)
    for child in el:                # then each child, in document order
        if child.tag == "DL":       # a definition list = a Nummer/letter enumeration
            out.append(render_list(child, depth))                  # hand it to the list renderer, which adds indentation
        elif child.tag == "P":      # a paragraph, usually one Absatz
            out.append("\n" + flatten(child, depth).strip() + "\n")  # newline-separated, so Absätze stay distinct
        else:                       # anything else (<pre>, <NB>, inline emphasis, ...)
            out.append(flatten(child, depth))                      # recurse without adding structure
        out.append(child.tail or "")  # THE EASY-TO-FORGET PART: text that follows the child's closing tag
    return "".join(out)


def tidy(text: str) -> str:
    """Collapse runs of spaces but keep line breaks AND leading indentation.

    The indentation is content here, not formatting: it is what says letter
    a) belongs under Nummer 1 rather than Nummer 2. So spaces are collapsed
    per line, leaving each line's leading whitespace intact.
    """
    lines = []
    for line in text.splitlines():  # process line by line, so the newlines survive
        body = line.strip()         # this line's content without surrounding whitespace
        if not body:                # a blank or whitespace-only line
            lines.append("")        # normalise it to a truly empty line
            continue                # nothing else to do for this line
        # Measure the original leading whitespace by how much lstrip() removed.
        indent = line[: len(line) - len(line.lstrip())]
        # Collapse internal runs of spaces/tabs to a single space, then put the
        # indentation we just measured back in front.
        lines.append(indent + re.sub(r"[ \t]+", " ", body))
    # Three or more newlines (two or more blank lines) become exactly one blank
    # line, so every record has a predictable shape.
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return out.strip()              # no leading or trailing blank lines in the stored text

def parse_law(xml_path: Path) -> tuple[list[dict], str, int]:
    """Parse one law's XML into (records, law title, number of §§ skipped)."""
    tree = ET.parse(xml_path)       # read and parse the whole file (a few hundred KB)
    records: list[dict] = []        # the § records we keep
    law_title = ""                  # the law's full official name, filled from the first norm
    skipped = 0                     # how many §§ were deliberately dropped, reported for sanity

    for norm in tree.iter("norm"):  # every <norm> in the document: one per §, plus structural ones
        abk_el = norm.find("./metadaten/jurabk")   # the law's short abbreviation, e.g. "ArbZG"
        # Guard both "tag missing" and "tag present but empty"; either would
        # otherwise raise AttributeError on .text.strip().
        abk = abk_el.text.strip() if abk_el is not None and abk_el.text else ""

        # The first norm is the law's own title block: no <enbez>, but it
        # carries <langue>, the law's full official name. Grab it for context.
        langue = norm.find("./metadaten/langue")
        if langue is not None and langue.text and not law_title:  # `not law_title` = keep only the first one seen
            law_title = langue.text.strip()

        enbez = norm.find("./metadaten/enbez")     # the section label, e.g. "§ 3"
        # No label, an empty label, or a label that is not a § (e.g. "Anlage 1",
        # "Inhaltsverzeichnis") means this norm is not a paragraph of law.
        if enbez is None or not enbez.text or not enbez.text.startswith("§"):
            continue  # structural/heading norm, not a paragraph
        section = enbez.text.strip()               # the citation label we store and print

        allow = ONLY_SECTIONS.get(abk)             # None unless this law is on the filter list
        if allow is not None and section not in allow:   # a filtered law, and this is not a wanted §
            skipped += 1
            continue

        content = norm.find("./textdaten/text/Content")  # where the actual legal text lives
        # flatten() turns the XML subtree into text, tidy() normalises whitespace.
        # A norm without a Content element yields "" and is dropped just below.
        text = tidy(flatten(content)) if content is not None else ""

        # Repealed sections have no substance; indexing them only invites
        # the retriever to return an empty rule.
        # strip("() ") handles the usual form, "(weggefallen)".
        if not text or text.strip("() ").lower() in {"weggefallen", "aufgehoben"}:
            skipped += 1
            continue

        titel = norm.find("./metadaten/titel")     # the §'s own heading, e.g. "Arbeitszeit der Arbeitnehmer"
        records.append({
            # Stable id, the key between chunks.jsonl and the vector index:
            # "ArbZG § 3" -> "ArbZG_3". Changing this format breaks the ids
            # step 3 stored in meta.json.
            "id": f"{abk} {section}".replace("§ ", "").replace(" ", "_"),
            "law": abk,                 # short form, for display and citation
            "law_title": law_title,     # full official name; step 3 embeds it as context
            "section": section,         # "§ 3"
            # Same two-part guard as above, collapsed into one expression.
            "title": (titel.text or "").strip() if titel is not None else "",
            "text": text,               # the cleaned legal text itself
            # The directory name under data/raw is the URL slug, so a citation
            # can link back to the official source.
            "source_url": f"https://www.gesetze-im-internet.de/{xml_path.parent.name}/",
        })

    return records, law_title, skipped


# Only runs when executed directly, so steps 4/5 can import parse_law().
if __name__ == "__main__":
    all_records: list[dict] = []        # every § from every law, in one list
    # BJNR*.xml is the naming convention of the law-text file inside each zip.
    # sorted() makes the row order deterministic, which the index depends on.
    for xml_path in sorted(RAW.glob("*/BJNR*.xml")):
        records, law_title, skipped = parse_law(xml_path)   # unpack the 3-tuple
        all_records.extend(records)                         # append this law's §§ to the global list
        chars = sum(len(r["text"]) for r in records)        # total text volume, a quick size check
        # One line per law: §§ kept vs skipped, total characters, and the law's
        # name truncated so the columns stay aligned.
        print(f"  {records[0]['law']:7s} {len(records):3d} kept, "
              f"{skipped:3d} skipped, {chars:>7,d} chars  {law_title[:40]}")

    with OUT.open("w", encoding="utf-8") as fh:   # "w" overwrites; UTF-8 is explicit because Windows defaults to cp1252
        for r in all_records:
            # JSONL: one self-contained JSON object per line, so the file can be
            # read incrementally. ensure_ascii=False keeps umlauts readable
            # instead of escaping them to \uXXXX.
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{len(all_records)} chunks -> {OUT}")
    # The longest § is the one at risk of exceeding the embedding model's token
    # limit (512 for E5), where the tail would be silently truncated -- so it is
    # worth seeing on every run.
    longest = max(all_records, key=lambda r: len(r["text"]))
    print(f"longest: {longest['law']} {longest['section']} "
          f"({len(longest['text']):,d} chars)")
