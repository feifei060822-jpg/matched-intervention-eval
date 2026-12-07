"""Invoke the pre-existing Fig. 2 plotting source against the preserved base records."""
from pathlib import Path
import runpy
import plot_blind as p
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    p.SRC=here.parent/'revision_20261130/results/blind';p.FIG=here/'figures';p.DESIGN=here/'design'
    p.FIG.mkdir(exist_ok=True);p.DESIGN.mkdir(exist_ok=True)
    p.main()
