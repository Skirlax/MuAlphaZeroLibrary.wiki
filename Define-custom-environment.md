# Define custom environment

You can define your custom environment by subclassing the abstract class MuZeroGame.
### An example for the atari game of Donkey Kong:
```python
import numpy as np
import torch as th
from gymnasium import make
from mu_alpha_zero import MuZeroGame


class DonkeyKongGame(MuZeroGame):
    def __init__(self):
        self.donkey_kong_env = make("ALE/DonkeyKong-v5", obs_type="rgb")
        self.is_done = False

    def get_next_state(self, action: int, player: int or None) -> (
            np.ndarray or th.Tensor, int, bool):
        obs, rew, done, _, _ = self.donkey_kong_env.step(action)
        return obs, rew, done

    def reset(self) -> np.ndarray or th.Tensor:
        obs, _ = self.donkey_kong_env.reset()
        return obs

    def get_noop(self) -> int:
        return 0

    def get_num_actions(self) -> int:
        return self.donkey_kong_env.action_space.n

    def game_result(self, player: int or None) -> bool or None:
        return self.is_done

    def make_fresh_instance(self):
        return DonkeyKongGame()

    def render(self):
        pass

    def frame_skip_step(self, action: int, player: int or None, frame_skip: int = 4) -> (
            np.ndarray or th.Tensor, int, bool):
        obs, rew, done = self.get_next_state(action, player)
        for i in range(frame_skip - 1):
            obs, rew, done = self.get_next_state(action, player)
        return obs, rew, done
```
### Explanation of key methods in this code:
```python
def frame_skip_step(self, action: int, player: int or None, frame_skip: int = 4)
```
Steps the environment frame_skip times and returns the final results.
```python
def get_noop(self)
```
Returns the index of the noop action in this environment.
```python
def game_result(self, player: int or None)
```
Returns true if the environment is done at the current time step, else false.

### Note
Some methods take the `player` argument. This is implemented because the library might inlcude two player functionality in MuZero (AlphaZero already has it). Currently, however, it doesn't do anything, but the methods stil expect it, so pass `None`.
