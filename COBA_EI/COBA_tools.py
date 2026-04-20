
from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np

import brainevent
import brainstate
import braintools
import brainunit as u
import jax

__all__ = [
    'CONN_NUM_BASE',
    'FixedNumConn',
    'plot_coba_raster',
    'to_decimal',
]

CONN_NUM_BASE = 80


def to_decimal(value, unit):
    if hasattr(value, 'to_decimal'):
        return value.to_decimal(unit)
    return value


def _resolve_conn_num(conn_num: Union[int, float], num_post: int) -> int:
    if isinstance(conn_num, float):
        if not 0.0 < conn_num <= 1.0:
            raise ValueError('Connection probability must be in (0, 1].')
        conn_num = int(num_post * conn_num)
    conn_num = int(conn_num)
    if conn_num <= 0:
        raise ValueError('Connection number must be positive.')
    return conn_num


def _size_tail(size) -> int:
    return int(size[-1] if isinstance(size, tuple) else size)


class FixedNumConn(brainstate.nn.Module):
    def __init__(
        self,
        in_size,
        out_size,
        conn_num: Union[int, float],
        efferent_target: str = 'post',
        data_type: str = 'binary',
        homo: bool = True,
        conn_weight_base: u.Quantity = 0.6 * u.mS,
        allow_multi_conn: bool = True,
        mv_layout: str = 'row_gather',
        seed: int = 0,
    ):
        super().__init__()

        if efferent_target != 'post':
            raise ValueError('Teaching FixedNumConn only supports efferent_target="post".')
        if data_type != 'binary':
            raise ValueError('Teaching FixedNumConn only supports data_type="binary".')
        if not allow_multi_conn:
            raise ValueError('Teaching FixedNumConn only supports allow_multi_conn=True.')
        if mv_layout != 'row_gather':
            raise ValueError('Teaching FixedNumConn only supports mv_layout="row_gather".')

        self.in_size = in_size
        self.out_size = out_size
        self.efferent_target = efferent_target
        self.data_type = data_type
        self.allow_multi_conn = allow_multi_conn
        self.mv_layout = mv_layout

        num_pre = _size_tail(in_size)
        num_post = _size_tail(out_size)
        self.conn_num = _resolve_conn_num(conn_num, num_post)

        with jax.ensure_compile_time_eval():
            rng = np.random.default_rng(seed)
            indices = rng.integers(
                0,
                num_post,
                size=(num_pre, self.conn_num),
                dtype=np.int32,
            )
            indices = u.math.asarray(indices, dtype=np.int32)

        weight = conn_weight_base * CONN_NUM_BASE / self.conn_num
        if homo:
            weight = u.math.asarray(weight, dtype=brainstate.environ.dftype())
        else:
            weight = u.math.full((num_pre, self.conn_num), weight)
            weight = u.math.asarray(weight, dtype=brainstate.environ.dftype())

        self.weight = brainstate.ParamState(weight)
        self.conn = brainevent.FixedPostNumConn(
            (self.weight.value, indices),
            shape=(num_pre, num_post),
        )

    def _current_conn(self) -> brainevent.FixedPostNumConn:
        """Materialize the current weighted connection view."""
        return self.conn.with_data(self.weight.value)

    def update(self, spk):
        """Convert spikes to a BinaryArray, then run event-driven transport."""
        event = brainevent.BinaryArray(spk)
        return event @ self._current_conn()

    def __rmatmul__(self, other):
        """Allow explicit demo code to write ``event @ self.exc_conn``."""
        return other @ self._current_conn()


def plot_coba_raster(
    *,
    title: str,
    num_neurons: int,
    firing_rate_hz: float,
    time_ms,
    spike_record,
    output_path,
):
    time_ms = np.asarray(time_ms, dtype=np.float32)
    spike_record = np.asarray(spike_record, dtype=np.bool_)
    output_path = Path(output_path)

    print(title)
    print(f'  neurons: {num_neurons}')
    print(f'  firing rate: {firing_rate_hz:.3f} Hz')
    print(f'  recorded steps: {time_ms.shape[0]}')
    print(f'  spike sample width: {spike_record.shape[1]} neurons')

    fig, ax = plt.subplots(figsize=(13, 5))
    braintools.visualize.raster_plot(
        time_ms,
        spike_record.astype(np.int32),
        markersize=2,
        ax=ax,
        xlim=(float(time_ms[0]), float(time_ms[-1])),
        ylim=(-1, spike_record.shape[1]),
        xlabel='Time (ms)',
        ylabel=f'Sampled Neuron ID (0-{spike_record.shape[1] - 1})',
        title='Recorded Spike Raster',
        show=False,
    )

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.show()
    plt.close(fig)
