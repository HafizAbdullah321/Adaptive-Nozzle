with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
for i, l in enumerate(lines):
    if 'shell_e = ' in l:
        print(f'Param anchor at line {i+1}: {l.strip()}')
    if 'adaptiveCompartmentVentingMargin' in l and 'dataset[' in l:
        print(f'Comp anchor at line {i+1}: {l.strip()}')
    if '"compartmentVenting": {' in l:
        print(f'Dict anchor at line {i+1}: {l.strip()}')
