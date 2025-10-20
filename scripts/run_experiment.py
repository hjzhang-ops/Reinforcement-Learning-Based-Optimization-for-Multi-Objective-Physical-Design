
import argparse
from train_rl_agent import train_agent
from evaluate_designs import evaluate_agent
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()

    metrics = train_agent(args.config)
    eval_returns = evaluate_agent(args.config, episodes=3)

    if args.visualize:
        plt.figure()
        plt.plot(metrics['episode'], metrics['reward'])
        plt.xlabel('Episode')
        plt.ylabel('Return')
        plt.title('Training Curve')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
