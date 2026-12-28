"""Train all four projects, saving model checkpoints and held-out reports."""
from threadpoolctl import threadpool_limits
from projects.premium.train import train as premium
from projects.credit_risk.train import train as credit
from projects.car_damage.train import train as car
from projects.medscope.train import train as medical

if __name__=="__main__":
    with threadpool_limits(limits=1):
        premium(); credit(); car(); medical()
