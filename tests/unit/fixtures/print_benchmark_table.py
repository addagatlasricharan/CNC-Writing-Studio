import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "backend"))
sys.path.insert(0, str(root_dir / "tests" / "unit"))

from fixtures.render_phase2b_refined_suite import run_suite

data = run_suite()

simp_total_strokes = sum(d['simplex']['strokes'] for d in data)
simp_total_lifts = sum(d['simplex']['lifts'] for d in data)
simp_total_draw = sum(d['simplex']['draw_mm'] for d in data)
simp_total_rapid = sum(d['simplex']['rapid_mm'] for d in data)
simp_total_z = sum(d['simplex']['z_mm'] for d in data)
simp_total_time = sum(d['simplex']['time_s'] for d in data)

cur_total_strokes = sum(d['cursive']['strokes'] for d in data)
cur_total_lifts = sum(d['cursive']['lifts'] for d in data)
cur_total_draw = sum(d['cursive']['draw_mm'] for d in data)
cur_total_rapid = sum(d['cursive']['rapid_mm'] for d in data)
cur_total_z = sum(d['cursive']['z_mm'] for d in data)
cur_total_time = sum(d['cursive']['time_s'] for d in data)

print("\n" + "="*112)
print(f"| {'Word':<12} | {'Font':<8} | {'Strokes':>7} | {'Lifts':>5} | {'Draw (mm)':>9} | {'Rapid (mm)':>10} | {'Z (mm)':>7} | {'Time (s)':>8} | {'Speedup':>12} |")
print("="*112)

for d in data:
    w = d['word']
    s = d['simplex']
    c = d['cursive']
    imp = d['improvement']
    print(f"| {w:<12} | Simplex  | {s['strokes']:>7d} | {s['lifts']:>5d} | {s['draw_mm']:>9.2f} | {s['rapid_mm']:>10.2f} | {s['z_mm']:>7.2f} | {s['time_s']:>8.2f} | {'-':>12} |")
    print(f"| {'':<12} | Cursive  | {c['strokes']:>7d} | {c['lifts']:>5d} | {c['draw_mm']:>9.2f} | {c['rapid_mm']:>10.2f} | {c['z_mm']:>7.2f} | {c['time_s']:>8.2f} | {imp['time_pct']:>+11.1f}% |")
    print("-" * 112)

time_tot_pct = (simp_total_time - cur_total_time) / simp_total_time * 100.0
stroke_tot_pct = (simp_total_strokes - cur_total_strokes) / simp_total_strokes * 100.0
lift_tot_pct = (simp_total_lifts - cur_total_lifts) / simp_total_lifts * 100.0
rapid_tot_pct = (simp_total_rapid - cur_total_rapid) / simp_total_rapid * 100.0
z_tot_pct = (simp_total_z - cur_total_z) / simp_total_z * 100.0
draw_tot_pct = (cur_total_draw - simp_total_draw) / simp_total_draw * 100.0

print(f"| {'AGGREGATE':<12} | Simplex  | {simp_total_strokes:>7d} | {simp_total_lifts:>5d} | {simp_total_draw:>9.2f} | {simp_total_rapid:>10.2f} | {simp_total_z:>7.2f} | {simp_total_time:>8.2f} | {'-':>12} |")
print(f"| {'':<12} | Cursive  | {cur_total_strokes:>7d} | {cur_total_lifts:>5d} | {cur_total_draw:>9.2f} | {cur_total_rapid:>10.2f} | {cur_total_z:>7.2f} | {cur_total_time:>8.2f} | {time_tot_pct:>+11.1f}% |")
print("="*112)
print(f"Net Improvement: Strokes: -{stroke_tot_pct:.1f}%, Lifts: -{lift_tot_pct:.1f}%, Rapid XY: -{rapid_tot_pct:.1f}%, Z Travel: -{z_tot_pct:.1f}%, Time: -{time_tot_pct:.1f}%")

