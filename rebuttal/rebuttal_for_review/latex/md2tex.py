#!/usr/bin/env python3
"""Convert a review-copy markdown file (rebuttal_for_review/review_*.md) to LaTeX in the partner's rebuttal style.

Supports the subset the rebuttals use: '#'/'##' headings, paragraphs, **bold**, *italic*, `code`, inline $..$ and
display $$..$$ math, pipe tables, '- ' and '1. ' lists, '> **Reviewer, X:** ...' quotes (grey reviewbox) and '---' rules.
  md2tex.py review_UbxB.md out.tex
"""
import re
import sys

ESC = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
       '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}


def esc_text(s):
    s = ''.join(ESC.get(c, c) for c in s)
    return s.replace('\x01', r'\textbf{').replace('\x02', '}').replace('\x03', r'\emph{').replace('\x04', '}')


def inline(s):
    s = re.sub(r'\*\*(.+?)\*\*', lambda m: '\x01' + m.group(1) + '\x02', s)
    s = re.sub(r'(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])', lambda m: '\x03' + m.group(1) + '\x04', s)
    out, i = [], 0
    for m in re.finditer(r'`([^`]+)`|\$(?!\$)(.+?)(?<!\\)\$', s):
        out.append(esc_text(s[i:m.start()]))
        if m.group(1) is not None:
            out.append(r'\texttt{' + ''.join(ESC.get(c, c) for c in m.group(1)) + '}')
        else:
            out.append('$' + m.group(2).replace('\x01', '').replace('\x02', '').replace('\x03', '').replace('\x04', '') + '$')
        i = m.end()
    out.append(esc_text(s[i:]))
    return ''.join(out)


def cells(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def head_cell(h, wrap):
    h = inline(h)
    if not h:
        return ''
    if wrap and len(h) > 14 and ' ' in h:
        words = h.split(' '); best = None
        for k in range(1, len(words)):
            a, b = ' '.join(words[:k]), ' '.join(words[k:])
            if best is None or max(len(a), len(b)) < best[0]:
                best = (max(len(a), len(b)), a, b)
        h = r'\makecell[b]{' + best[1] + r'\\' + best[2] + '}'
    return r'\textbf{' + h + '}'


def table(rows):
    head, sep, body = cells(rows[0]), cells(rows[1]), [cells(r) for r in rows[2:]]
    n = len(head)
    body = [r + [''] * (n - len(r)) for r in body]
    aligns = []
    for j, sp in enumerate(sep[:n]):
        longest_body = max([0] + [len(r[j]) for r in body])
        if longest_body > 30:
            aligns.append('L')
        elif sp.endswith(':') and not sp.startswith(':'):
            aligns.append('r')
        elif sp.startswith(':') and sp.endswith(':'):
            aligns.append('c')
        else:
            aligns.append('l')
    text_table = 'L' in aligns
    spec = ''.join(aligns)
    hdr = ' & '.join(head_cell(h, aligns[j] != 'L') for j, h in enumerate(head)) + r' \\'
    rowsx = [' & '.join(inline(c) for c in r) + r' \\' for r in body]
    if text_table:
        inner = [f'\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}', r'\toprule', hdr, r'\midrule'] + rowsx + [r'\bottomrule', r'\end{tabularx}']
        return '\n'.join([r'\begin{center}\small'] + inner + [r'\end{center}'])
    inner = [f'\\begin{{tabular}}{{{spec}}}', r'\toprule', hdr, r'\midrule'] + rowsx + [r'\bottomrule', r'\end{tabular}']
    return '\n'.join([r'\begin{center}\small\adjustbox{max width=\linewidth}{%'] + inner + [r'}\end{center}'])


def convert(md, short):
    L = md.split('\n')
    out, i, title = [], 0, None
    para = []

    def flush():
        if para:
            out.append(inline(' '.join(x.strip() for x in para)))
            out.append('')
            para.clear()
    while i < len(L):
        line = L[i]
        s = line.strip()
        if s == '':
            flush(); i += 1; continue
        if s.startswith('$$'):
            flush()
            body = s[2:]
            if body.endswith('$$') and len(body) >= 2:
                body = body[:-2]; i += 1
            else:
                i += 1
                while i < len(L) and not L[i].strip().endswith('$$'):
                    body += '\n' + L[i]; i += 1
                if i < len(L):
                    body += '\n' + L[i].strip()[:-2]; i += 1
            out.append(r'\[' + body.strip() + r'\]'); out.append(''); continue
        if s.startswith('# '):
            flush(); title = s[2:]; i += 1; continue
        if s.startswith('## '):
            flush(); out.append(r'\rpart{' + inline(s[3:]) + '}'); i += 1; continue
        if s == '---':
            flush(); out.append(r'\medskip\noindent{\color{rsgray}\rule{\linewidth}{0.4pt}}\medskip'); i += 1; continue
        if s.startswith('>'):
            flush()
            q = []
            while i < len(L) and L[i].strip().startswith('>'):
                q.append(L[i].strip()[1:].strip()); i += 1
            q = ' '.join(q)
            m = re.match(r'\*\*(.+?):\*\*\s*(.*)', q)
            lab, txt = (m.group(1), m.group(2)) if m else ('Reviewer', q)
            out.append(r'\begin{reviewbox}{' + inline(lab) + '}' + inline(txt) + r'\end{reviewbox}'); out.append('')
            continue
        if s.startswith('|') and i + 1 < len(L) and re.match(r'^\|?\s*:?-{2,}', L[i + 1].strip()):
            flush()
            rows = []
            while i < len(L) and L[i].strip().startswith('|'):
                rows.append(L[i]); i += 1
            out.append(table(rows)); out.append(''); continue
        if re.match(r'^(- |\d+\. )', s):
            flush()
            kind = 'itemize' if s.startswith('- ') else 'enumerate'
            items = []
            while i < len(L) and (re.match(r'^\s*(- |\d+\. )', L[i]) or (L[i].startswith('  ') and L[i].strip() and items)):
                t = L[i].strip()
                if re.match(r'^(- |\d+\. )', t) and not L[i].startswith('    '):
                    items.append(re.sub(r'^(- |\d+\. )', '', t))
                else:
                    items[-1] += ' ' + re.sub(r'^(- |\d+\. )', '', t)
                i += 1
            out.append(f'\\begin{{{kind}}}' + ''.join('\n\\item ' + inline(t) for t in items) + f'\n\\end{{{kind}}}'); out.append('')
            continue
        para.append(line); i += 1
    flush()
    head = [r'\documentclass[11pt]{article}', r'\usepackage{reviewstyle}', r'\rheader{' + inline(short) + '}',
            r'\begin{document}', r'\rtitle{' + inline(title or short) + '}', '']
    return '\n'.join(head + out + [r'\end{document}', ''])


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    md = open(src, encoding='utf-8').read()
    name = re.search(r'Reviewer (\w+)', md).group(1)
    open(dst, 'w', encoding='utf-8').write(convert(md, f'Response to Reviewer {name} (review copy)'))
