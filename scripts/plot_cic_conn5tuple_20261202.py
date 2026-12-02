"""Plot verified scores and gains over the ten published partitions."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from cic_conn5tuple_full_refit_20261202 import RESULT
from qualify_cic_conn5tuple_public_best_20261202 import RANK
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import ROOT, RESEARCH


def plot():
    proof=read_json(RANK)
    assert proof['passed'] and proof['result_sha256']==sha256(RESULT)
    result=read_json(RESULT)
    seeds=np.array([row['seed'] for row in result['runs']])
    reference=np.array([row['reference_macro_f1'] for row in result['runs']])
    current=np.array([row['metrics']['macro_f1'] for row in result['runs']])
    difference=current-reference
    navy, green, grid = '#223958', '#00816F', '#D9E2EA'
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,(score_panel,gain_panel)=plt.subplots(1,2,figsize=(10.8,4.1),layout='constrained',width_ratios=(1.3,1))
    score_panel.plot(seeds,reference,color=navy,marker='o',label=f'Published  {reference.mean():.4f}',linewidth=2)
    score_panel.plot(seeds,current,color=green,marker='s',label=f'FlowScope  {current.mean():.4f}',linewidth=2)
    score_panel.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    score_panel.set_ylim(max(0,min(reference.min(),current.min())-.025),1.009)
    score_panel.set_title('Macro-F1 on each test split',loc='left',fontweight='bold')
    score_panel.legend(frameon=False,loc='best')
    gain_panel.bar(seeds,difference*100,color=np.where(difference>=0,green,'#C56F60'),width=.67)
    gain_panel.axhline(0,color=navy,linewidth=.9)
    gain_panel.set_ylabel('Percentage points')
    gain_panel.set_title('Paired score difference',loc='left',fontweight='bold')
    for axis in (score_panel,gain_panel):
        axis.set_axisbelow(True)
        axis.grid(axis='y',color=grid,linewidth=.8)
        axis.set_xticks(seeds)
        axis.set_xlabel('Published partition seed')
        axis.spines['left'].set_color(grid)
        axis.spines['bottom'].set_color(grid)
    fig.suptitle('Corrected CIC-IDS2017 | Five-class connection-grouped benchmark',x=.02,ha='left',fontweight='bold',fontsize=14)
    path=ROOT/'output/figures/cic2017_connection_benchmark_20261202'
    path.parent.mkdir(parents=True,exist_ok=True)
    outputs=[path.with_suffix('.png'),path.with_suffix('.pdf')]
    for target in outputs:
        fig.savefig(target,dpi=240)
    plt.close(fig)
    write_json(RESEARCH/'cic_conn5tuple_figure_20261202.json',
               dict(passed=True,inputs=sha256(RESULT),files=[dict(path=str(file),sha256=sha256(file)) for file in outputs]))


if __name__=='__main__':
    plot()
