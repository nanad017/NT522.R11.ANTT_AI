import json, sys, re
from pathlib import Path
src, dst, slug, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
assert re.sub(r'[^a-z0-9]+','-',title.lower()).strip('-') == slug.split('/')[1], 'title must slugify to id'
dst.mkdir(parents=True, exist_ok=False)
meta = json.loads((src/'kernel-metadata.json').read_text()); meta['id']=slug; meta['title']=title
(dst/'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
nb = json.loads((src/'train.ipynb').read_text()); n=0
for c in nb['cells']:
    s=''.join(c['source']); o=s
    s=s.replace('"--seeds", "13", "42", "2026",','"--seeds", "2026",').replace('for s in (13, 42, 2026):','for s in (2026,):')
    s=re.sub(r'\(3 seeds on T4 x2\)','(seed 2026 only, completing the 3-seed set)',s)
    if c['cell_type']=='markdown': s=re.sub(r'^# .*', '# '+title, s, count=1)
    n+= s!=o; c['source']=s.splitlines(keepends=True)
code=''.join(''.join(c['source']) for c in nb['cells'])
assert '"--seeds", "2026",' in code and 'for s in (2026,):' in code and '"13", "42"' not in code, 'seed edit failed'
(dst/'train.ipynb').write_text(json.dumps(nb, indent=1))
print(dst, 'cells changed', n)
