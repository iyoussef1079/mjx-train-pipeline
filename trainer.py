"""
Handles the training process for the PPO agent.
"""
import functools
from datetime import datetime

from brax.training.agents.ppo import train as ppo
from brax.io import model

def train_agent(env, progress_fn=None):
    """
    Configures and runs the PPO training loop.

    Args:
        env: The environment to train the agent on.
        progress_fn: A function to call with training progress.

    Returns:
        A tuple containing the inference function and the trained parameters.
    """
    train_fn = functools.partial(
        ppo.train,
        num_timesteps=1_000_000, # A more reasonable number for actual training
        num_evals=10,
        reward_scaling=0.1,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=10,
        num_minibatches=32,
        num_updates_per_batch=8,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-3,
        num_envs=2048,
        batch_size=1024,
        seed=0
    )

    times = [datetime.now()]

    def default_progress(num_steps, metrics):
        times.append(datetime.now())
        print(f"  Step {num_steps}: Reward = {metrics['eval/episode_reward']:.3f}")

    # Use the provided progress function or the default one
    progress_callback = progress_fn if progress_fn else default_progress

    print("Starting PPO training...")
    make_inference_fn, params, _ = train_fn(
        environment=env,
        progress_fn=progress_callback
    )
    print(f"Training complete in {times[-1] - times[0]}")

    return make_inference_fn, params

def save_model(path, params):
    """Saves the model parameters to a specified path."""
    model.save_params(path, params)
    print(f"Model saved to {path}")

def load_model(path):
    """Loads model parameters from a specified path."""
    params = model.load_params(path)
    print(f"Model loaded from {path}")
    return params