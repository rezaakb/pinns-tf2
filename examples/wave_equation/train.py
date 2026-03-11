from typing import Dict, Optional

import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig

import pinnstf2


C = 1.0  # wave speed


def read_data_fn(root_path):
    """Generate analytical reference data for the 1D wave equation.

    Exact solution: u(x, t) = sin(pi*x) * cos(pi*c*t)
    satisfying u_tt = c^2 * u_xx with u(0,t) = u(1,t) = 0.

    :param root_path: The root directory containing the data (unused for analytical data).
    :return: Dictionary with exact solution array.
    """

    nx, nt = 256, 201
    x = np.linspace(0, 1, nx)
    t = np.linspace(0, 1, nt)
    X, T = np.meshgrid(x, t, indexing="ij")
    exact_u = np.sin(np.pi * X) * np.cos(np.pi * C * T)
    return {"u": exact_u}


def pde_fn(
    outputs: Dict[str, tf.Tensor],
    x: tf.Tensor,
    t: tf.Tensor,
):
    """Define the wave equation PDE residual: u_tt - c^2 * u_xx = 0.

    :param outputs: Dictionary of network outputs.
    :param x: Spatial coordinate tensor.
    :param t: Temporal coordinate tensor.
    :return: Updated outputs with PDE residual.
    """

    u_x, u_t = pinnstf2.utils.gradient(outputs["u"], [x, t])
    u_xx = pinnstf2.utils.gradient(u_x, x)
    u_tt = pinnstf2.utils.gradient(u_t, t)
    outputs["f"] = u_tt - C**2 * u_xx
    return outputs


def output_fn(
    outputs: Dict[str, tf.Tensor],
    x: tf.Tensor,
    t: tf.Tensor,
):
    """Compute velocity field for initial velocity enforcement.

    :param outputs: Dictionary of network outputs.
    :param x: Spatial coordinate tensor.
    :param t: Temporal coordinate tensor.
    :return: Updated outputs with velocity field.
    """

    outputs["v"] = pinnstf2.utils.gradient(outputs["u"], t)
    return outputs


@hydra.main(version_base="1.3", config_path="configs", config_name="config.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """

    pinnstf2.utils.extras(cfg)

    metric_dict, _ = pinnstf2.train(
        cfg, read_data_fn=read_data_fn, pde_fn=pde_fn, output_fn=output_fn
    )

    metric_value = pinnstf2.utils.get_metric_value(
        metric_dict=metric_dict, metric_names=cfg.get("optimized_metric")
    )

    return metric_value


if __name__ == "__main__":
    main()
