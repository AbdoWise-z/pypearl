<a name="readme-top"></a>

<div align="center">
  <img src="images/pearl-logo.png" alt="PEARL logo" height="180">

  <h1 align="center">PEARL</h1>
  <p align="center">
    A Python library that compares reinforcement learning agents by explaining them
    <br />
    <br />
    <a href="#getting-started">Getting Started</a>
    ·
    <a href="#explainability-methods">Methods</a>
    ·
    <a href="https://github.com/P-E-A-R-L/PearlLab">PearlLab, the desktop app</a>
  </p>
</div>

## About The Project

Two agents can earn the same reward for very different reasons. PEARL runs them side by side, explains every decision with methods such as SHAP and LIME, and gives each agent a score for how well it pays attention to the things that matter.

This is the library behind [PearlLab](https://github.com/P-E-A-R-L/PearlLab), our graduation project at Cairo University (2025), sponsored by Ericsson.

<table>
<tr>
<td align="center" width="50%">
<img src="images/shap.png" alt="SHAP values for two Lunar Lander agents" width="100%"><br /><sub>SHAP on two Lunar Lander agents</sub>
</td>
<td align="center" width="50%">
<img src="images/assault_lime.png" alt="LIME on two Assault agents" width="100%"><br /><sub>LIME on two Assault agents, after 15M and 5M steps</sub>
</td>
</tr>
</table>

## Getting Started

> Don't use `pip install pypearl`. That is a different project with the same name.

1. Clone the repository and install the dependencies:

    ```sh
    git clone https://github.com/P-E-A-R-L/pypearl.git
    cd pypearl
    pip install -r pearl/requirements.txt
    pip install shap lime scikit-learn scikit-image "gymnasium[box2d]"
    ```

2. Run an example from the repository's root folder. This one compares two Lunar Lander agents that are included in the repository:

    ```sh
    python test_pearl.py
    ```

### Compare your own agents

`Pearl.eval` runs every agent in its own environment and returns one score per agent:

```python
import pearl.Pearl as Pearl

scores = Pearl.eval(
    agents=[agent_a, agent_b],
    env_factory=lambda agent: make_env(),
    methods_factory=[
        lambda agent: TabularShapExplainability(device, mask, feature_names),
        lambda agent: TabularLimeExplainability(device, mask, feature_names),
    ],
    methods_weights=[0.5, 0.5],
    max_episodes=2,
)
```

See [test_pearl.py](test_pearl.py) for a complete version.

| Option        | Values                                                                                          |
|---------------|-------------------------------------------------------------------------------------------------|
| `scorePolicy` | `PEARL` uses the explainability methods, `REWARD` uses the reward, and `MIXED` uses both with weights |
| `stepPolicy`  | `INDEPENDENT` lets each agent act on its own. `BEST_AGENT`, `WORST_AGENT` and `RANDOM` choose the action for all of them |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Explainability Methods

| Method                                                       | Works on           | How it explains a decision                                        |
|--------------------------------------------------------------|--------------------|-------------------------------------------------------------------|
| `ShapExplainability`, `TabularShapExplainability`            | Images, tables     | How much every input added to or took away from the action's value |
| `LimeExplainability`, `TabularLimeExplainability`            | Images, tables     | Changes parts of the input and sees which ones matter             |
| `LinearModelUTreeExplainability` (LMUT)                      | Images, tables     | Copies the agent with a decision tree and linear models           |
| `StabilityExplainability`                                    | Images, tables     | Adds noise to the input and checks if the agent changes its mind  |

SHAP, LIME and LMUT also use a **mask**, which says which parts of the input should matter. The library has masks for Assault and Lunar Lander.

## Extending It

Everything is built on a few base classes, so you can add your own parts:

| Class                  | File                  | What to implement                                              |
|------------------------|-----------------------|----------------------------------------------------------------|
| `RLAgent`              | `pearl/agent.py`      | `predict` and `get_q_net`                                      |
| `RLEnvironment`        | `pearl/env.py`        | `reset`, `step` and `get_observations`. Rewards are a dictionary, so you can split them into parts |
| `ExplainabilityMethod` | `pearl/method.py`     | `explain` and `value`, plus hooks before and after every step  |
| `Mask`                 | `pearl/mask.py`       | `update` and `compute`                                         |

There are ready agents for PyTorch policies, PyTorch DQNs and Stable-Baselines3 DQNs, and `GymRLEnv` wraps any Gymnasium environment.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Team

This project was developed by
<table>
<tr>

<td align="center">
<a href="https://github.com/AbdoWise-z" target="_blank">
<img src="https://avatars.githubusercontent.com/u/82497296?v=4" width="150px;" alt="Avatar" style="border-radius: 50%;"/><br /><sub><b>Abdelrahman Mahmoud</b></sub><br/></a>
</td>

<td align="center">
<a href="https://github.com/MoSobhy01" target="_blank">
<img src="https://avatars.githubusercontent.com/u/94849658?v=4" width="150px;" alt="Avatar" style="border-radius: 50%;"/><br /><sub><b>Mahmoud Sobhy</b></sub><br/></a>
</td>

<td align="center">
<a href="https://github.com/YoussefMoRabie" target="_blank">
<img src="https://avatars.githubusercontent.com/u/78663127?v=4" width="150px;" alt="Avatar" style="border-radius: 50%;"/><br /><sub><b>Youssef Rabie</b></sub><br/></a>
</td>

<td align="center">
<a href="https://github.com/Youssef-Hagag" target="_blank">
<img src="https://avatars.githubusercontent.com/u/94843229?v=4" width="150px;" alt="Avatar" style="border-radius: 50%;"/><br /><sub><b>Youssef Hagag</b></sub><br/></a>
</td>

</tr>
</table>

Supervised by Dr. Mostafa Mahmoud.

## License

Distributed under the MIT License. See `LICENSE` for more information.
