import glob, os
here = os.path.dirname(os.path.abspath(__file__))
parts = sorted(glob.glob(os.path.join(here, 'src', '[0-9][0-9]_*.py')))
out = os.path.join(here, 'rome_diorama.py')
with open(out, 'w') as f:
    for p in parts:
        f.write('\n# >>>>>>>>>>>>>>>>>>>> %s\n' % os.path.basename(p))
        f.write(open(p).read())
print('wrote', out, sum(1 for _ in open(out)), 'lines')
