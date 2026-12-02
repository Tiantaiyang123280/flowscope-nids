import sys
if __name__=='__main__':
    assert sys.argv[1]=='run'
    if len(sys.argv)>2 and sys.argv[2]=='evaluate':
        from .weak_hierarchy_final_eval import official_evaluate
        official_evaluate()
    else:
        from .weak_hierarchy_final import train_and_freeze
        train_and_freeze()
