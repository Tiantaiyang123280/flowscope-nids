from threadpoolctl import threadpool_limits
from .weak_affine_focus import run
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
