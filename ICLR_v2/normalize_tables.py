"""Give every table body the same font size (\\footnotesize) and keep captions at the document size.

Rewrites, in place, the table and longtable blocks of the given .tex files (default: sections/*.tex that the
paper inputs and generated/*.tex). Size switches that set a table's font are replaced; the small
{\\scriptsize$\\pm$...} SD subscripts inside cells are left as they are. Run after the builders (build.sh).
"""
import re, sys
from pathlib import Path

P = Path(__file__).resolve().parent
SIZE = re.compile(r'(?<!\{)\\(tiny|scriptsize|footnotesize|small|normalsize)\b(?!\$)')
BODY = r'\footnotesize'


def caption_end(s, i):
    """Index just past the \\caption{...} argument that starts at s[i:]."""
    j = s.index('{', i) + 1; depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    m = re.match(r'\s*\\label\{[^}]*\}', s[j:])
    return j + (m.end() if m else 0)


def fix_table(block):
    if '\\caption' not in block:
        return SIZE.sub(lambda m: BODY, block)
    c = block.index('\\caption')
    head, rest = block[:c], block[c:]
    head = SIZE.sub('', head)                      # caption keeps the document size
    e = caption_end(rest, 0)
    cap, body = rest[:e], rest[e:]
    body = SIZE.sub(lambda m: BODY, body)
    if BODY not in body.split('\\begin{tabular}')[0]:
        body = '\n' + BODY + body
    return head + cap + body


def fix(s):
    s = re.sub(r'\\begin\{table\}.*?\\end\{table\}', lambda m: fix_table(m.group(0)), s, flags=re.S)
    # longtables: the font is set in the group that encloses them
    s = re.sub(r'\\begingroup\s*\\(scriptsize|small|tiny)\b', r'\\begingroup' + BODY.replace('\\', '\\\\'), s)
    s = re.sub(r'\\begin\{longtable\}.*?\\end\{longtable\}', lambda m: SIZE.sub(lambda x: BODY, m.group(0)), s, flags=re.S)
    return s


if __name__ == '__main__':
    files = [Path(a) for a in sys.argv[1:]] or sorted((P / 'generated').glob('*.tex'))
    for f in files:
        s = f.read_text(); t = fix(s)
        if t != s:
            f.write_text(t); print('normalized', f)
