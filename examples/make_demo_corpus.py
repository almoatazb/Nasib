# -*- coding: utf-8 -*-
"""Create a small SYNTHETIC corpus (pseudo-Arabic word streams, not real texts) to test the installation.

    python examples/make_demo_corpus.py demo_corpus

Layout written:  demo_corpus/KnownAuthors/*.txt   (6 authors x 2 texts, header 'المؤلف:' + '-----')
                 demo_corpus/UnknownTexts/*.txt   (2 texts generated in the style of authors 2 and 4)
The texts are random and meaningless; they only exercise the pipeline. Use real editions for any scholarly result.
"""
import os, random, shutil, sys

root = sys.argv[1] if len(sys.argv) > 1 else 'demo_corpus'
rng = random.Random(1)
BASE = ['في', 'من', 'على', 'الى', 'ان', 'قال', 'كان', 'هذا', 'الله', 'المسيح', 'الكنيسه', 'الناس', 'العالم', 'الحكمه', 'الايمان',
        'الروح', 'القلب', 'الارض', 'السماء', 'الملك', 'الاب', 'الابن', 'الكتاب', 'الامر', 'الحق']
authors = []
for i in range(6):
    own = [f'كلمه{chr(0x621 + (i * 7 + j) % 25)}{chr(0x621 + (i * 3 + j * 5) % 25)}{chr(0x621 + j % 25)}' for j in range(60)]
    w = [rng.random() ** (1 + i % 3) for _ in BASE]
    authors.append((own, w))

def gen(i, n):
    own, w = authors[i]
    toks = []
    while len(toks) < n:
        sent = [rng.choice(own) if rng.random() < 0.25 else rng.choices(BASE, w)[0] for _ in range(rng.randint(5 + i, 12 + 2 * i))]
        toks += sent + ['.']
    return ' '.join(toks)

shutil.rmtree(root, ignore_errors=True)
os.makedirs(os.path.join(root, 'KnownAuthors')); os.makedirs(os.path.join(root, 'UnknownTexts'))
for i in range(6):
    for k in range(2):
        with open(os.path.join(root, 'KnownAuthors', f'0{300 + i} - text{i}{k}.txt'), 'w', encoding='utf-8') as f:
            f.write(f'المؤلف: المؤلف{i}\nالعنوان: نص{k}\n-----\n' + gen(i, 14000))
for name, i in (('unknown_a', 2), ('unknown_b', 4)):
    with open(os.path.join(root, 'UnknownTexts', f'{name}.txt'), 'w', encoding='utf-8') as f:
        f.write('العنوان: مجهول\n-----\n' + gen(i, 16000))
print('demo corpus written to', root)
