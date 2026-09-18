"""Run the rank study after the manually audited implementation gate."""
from common import *
from launch_r4 import main,fetch_many,EXTRA
import control as s

def run():
    assert json.loads((R/'validation/release.json').read_text())['passed']
    s.c.state('training_matched_rank_variants');main('train')
    s.c.state('evaluating_rank_variants');main('eval')
    import report
    report.main()
    s.tasks([s.shell('spectral_analysis','python spectrum.py',EXTRA)],minutes=10)
    fetch_many(['validation/spectrum.json','results/spectrum.json'])
    s.c.state('rank_curve_complete_exact128')
if __name__=='__main__':
    try:run()
    except Exception as e:s.c.state('stopped: '+repr(e));raise
