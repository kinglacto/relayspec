import re
from pathlib import Path
R = Path('/home/yashas/spec_decode')
txt = (R/'iclr_review.md').read_text()
blocks = re.split(r'(?m)^Official Review of Submission57326 by Reviewer ', txt)[1:]
rev = {}
for b in blocks:
    name = b.split('\n',1)[0].strip()
    def grab(a, z):
        m = re.search(a + r'\s*\n(.*?)\n' + z, b, re.S); return m.group(1).strip() if m else ''
    d = {k: re.search(k + r': (.*)', b).group(1).strip() for k in ('Presentation','Informativeness','Soundness','Rating','Confidence')}
    d['W'] = [p.strip() for p in re.split(r'\n\s*\n', grab('Critical Weaknesses:', 'Questions For Authors:')) if p.strip()]
    d['Q'] = [p.strip() for p in re.split(r'\n\s*\n', grab('Questions For Authors:', 'Flag For Ethics Review:')) if p.strip()]
    rev[name] = d
def q(label, text):
    return f'> **Reviewer, {label}:** ' + ' '.join(text.split()) + '\n'
def header(name):
    d = rev[name]
    return (f"# Response to Reviewer {name}\n\n"
            f"*Reviewer scores: Rating {d['Rating'].split(':')[0]} ({d['Rating'].split(': ',1)[1].lower()}), Soundness {d['Soundness'].split(':')[0]}, Presentation {d['Presentation'].split(':')[0]}, "
            f"Informativeness {d['Informativeness'].split(':')[0]}, Confidence {d['Confidence'].split(':')[0]}*\n\n"
            )
def insert(md, rules):
    out = []
    for line in md.split('\n'):
        out.append(line)
        for pat, quotes in rules:
            if re.match(pat, line.strip()):
                out.append('')
                for lab, t in quotes: out.append(q(lab, t))
    return '\n'.join(out)
def counts(name): return len(rev[name]['W']), len(rev[name]['Q'])
for n in rev: print(n, counts(n))
W = lambda n,i: (f'Weakness {i}', rev[n]['W'][i-1]); Q = lambda n,i: (f'Question {i}', rev[n]['Q'][i-1])
D = R/'rebuttal/rebuttal_drafts'; P = R/'rebuttal/partner_rebuttal/openreview_markdown'; O = R/'rebuttal/rebuttal_for_review'
jobs = {
 'UbxB': (D/'UbxB.md', [(r'^## Weakness 1 & Question 1$', [W('UbxB',1), Q('UbxB',1)]), (r'^## Weakness 2$', [W('UbxB',2)]), (r'^## Question 2$', [Q('UbxB',2)])]),
 '1TGT': (D/'1TGT.md', [(r'^## Weakness 1$', [W('1TGT',1)]), (r'^## Weakness 2$', [W('1TGT',2)]), (r'^## Weakness 3$', [W('1TGT',3)]), (r'^## Question 1$', [Q('1TGT',1)])]),
 'aBh8': (P/'rebuttal_aBh8.md', [(r'^\*\*W1a:', [W('aBh8',1)]), (r'^\*\*W2:', [W('aBh8',2)]), (r'^\*\*Q1:', [Q('aBh8',1)])]),
 '24zd': (P/'rebuttal_24zd.md', [(r'^\*\*W1 and Q1:', [W('24zd',1), Q('24zd',1)]), (r'^\*\*W1 and Q2:', [Q('24zd',2)]), (r'^\*\*W2 and Q3:', [W('24zd',2), Q('24zd',3)])]),
}
import sys
ONLY = set(sys.argv[1:])
for name, (src, rules) in jobs.items():
    if ONLY and name not in ONLY:
        continue
    md = src.read_text()
    new = header(name) + insert(md, rules)
    nq = new.count('> **Reviewer,')
    (O/f'review_{name}.md').write_text(new)
    print(name, 'quotes inserted:', nq, '->', O/f'review_{name}.md')
