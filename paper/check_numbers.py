"""Check that every decimal or scientific number in paper/sections/*.tex comes from docs/results (via paper/numbers.json).
    python paper/check_numbers.py [files...]       exit 1 and list the offenders if any number is not in the allowed set
A number is allowed if it equals a result or derived value rounded to 0-4 decimals or to 1-3 significant figures, or if it is
listed in paper/numbers_whitelist.txt (setup constants such as the learning rate, with a reason per line). Plain integers
(step counts, timesteps, years, sample counts) are not checked.
"""
import glob, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# scientific forms first, so that "1.8 \\times 10^{4}" is read as one number and not as 1.8
NUM = re.compile(r"(?<![\w.\\{-])(\d+(?:\.\d+)?\s*(?:\\times|\\cdot|e)\s*10\^\{?-?\d+\}?|\d+(?:\.\d+)?e-?\d+|\d+\.\d+)")


def parse(tok):
    tok = tok.replace(" ", "")
    m = re.match(r"^(\d+(?:\.\d+)?)(?:(?:\\times|\\cdot|e)10\^\{?(-?\d+)\}?|e(-?\d+))$", tok)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2) or m.group(3))
    return float(tok)


def round_sig(v, k):
    if v == 0:
        return 0.0
    return round(v, k - 1 - int(math.floor(math.log10(abs(v)))))


def allowed_set(known):
    vals = list(known["results"]) + list(known["derived"].values())
    out = set()
    for v in vals:
        for d in range(5):
            out.add(round(v, d))
        for k in (1, 2, 3):
            out.add(round_sig(v, k))
    wl = os.path.join(HERE, "numbers_whitelist.txt")
    if os.path.exists(wl):
        for line in open(wl, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if line:
                out.add(float(line.split()[0]))
    return out


def check_file(path, known):
    allowed = allowed_set(known)
    bad = []
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"(?<!\\)%.*", "", text)  # drop comments
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", text, flags=re.S)  # drawing lengths are not results
    text = re.sub(r"\\(cite|ref|label|eqref|input|includegraphics|url)\*?(\[[^\]]*\])?\{[^}]*\}", "", text)
    for ln, line in enumerate(text.splitlines(), 1):
        for tok in NUM.findall(line):
            x = parse(tok)
            if not any(math.isclose(x, a, rel_tol=1e-9, abs_tol=1e-12) for a in allowed):
                bad.append((ln, tok.strip(), x))
    return bad


def main(argv):
    known = json.load(open(os.path.join(HERE, "numbers.json")))
    files = argv or sorted(glob.glob(os.path.join(HERE, "sections", "*.tex")))
    n_bad = 0
    for f in files:
        for ln, tok, x in check_file(f, known):
            print(f"{os.path.relpath(f, os.path.dirname(HERE))}:{ln}: {tok} (= {x:g}) is not a result/derived/whitelisted number")
            n_bad += 1
    print(f"{len(files)} files checked, {n_bad} unknown numbers")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
