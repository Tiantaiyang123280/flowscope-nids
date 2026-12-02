import sys
from .robust_hierarchy_final import train_and_freeze, official_evaluate

if __name__ == '__main__':
    assert sys.argv[1] == 'run'
    if len(sys.argv)>2 and sys.argv[2]=='evaluate': official_evaluate()
    else: train_and_freeze()
