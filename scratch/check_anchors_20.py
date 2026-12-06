with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
for i, l in enumerate(lines):
    if 'thermal_sf = ' in l:
        print(f'Param anchor at line {i+1}: {l.strip()}')
    if 'adaptiveThermalMarginOfSafety' in l and 'dataset[' in l:
        print(f'Comp anchor at line {i+1}: {l.strip()}')
    if '"internalParticleRadiation": {' in l:
        print(f'Dict anchor at line {i+1}: {l.strip()}')
