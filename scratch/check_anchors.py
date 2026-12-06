with open('nozzle_sim_21_v4_evidence.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
for i, l in enumerate(lines):
    if 'acoustic_endurance = ' in l:
        print(f'Param anchor at line {i+1}: {l.strip()}')
    if 'adaptiveAcousticFatigueMargin' in l and 'dataset[' in l:
        print(f'Comp anchor at line {i+1}: {l.strip()}')
    if '"aeroacousticNoise": {' in l:
        print(f'Dict anchor at line {i+1}: {l.strip()}')
