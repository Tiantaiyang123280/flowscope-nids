from threadpoolctl import threadpool_limits
from .sequence_markov_focus import run
if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
