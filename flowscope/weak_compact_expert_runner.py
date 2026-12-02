from threadpoolctl import threadpool_limits
from .weak_compact_expert_focus import run
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
