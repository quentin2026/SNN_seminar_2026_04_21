"""使用显式 brainevent 事件传播实现教学版 COBA E/I 网络。
- brainstate: 负责模块/状态管理、JIT 编译以及仿真循环。
- brainpy.state: 负责神经元、突触以及突触输出模型。
- brainevent: 负责事件对象以及事件驱动的稀疏通信。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Union

import brainpy
import brainstate
import braintools
import brainunit as u
import jax
import jax.numpy as jnp

import brainevent

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from COBA_tools import FixedNumConn, plot_coba_raster, to_decimal


class COBAEINet(brainstate.nn.Module):
    """在 update() 中显式执行 ``event @ FixedNumConn`` 的平衡 COBA 网络。"""

    def __init__(
        self,
        scale: float = 1.0,
        *,
        conn_num: Union[int, float] = 80,
        homo: bool = True,
        seed: int = 0,
        num_record_steps: int = 0,
        spike_record_count: int = 100,
    ):
        # --- 初始化 ------------------------------------------------

        super().__init__()
        self.n_exc = int(3200 * scale)
        self.n_inh = int(800 * scale)
        self.num = self.n_exc + self.n_inh

        # --- 记录配置 ----------------------------------------------

        self.num_record_steps = int(num_record_steps)
        self.spike_record_count = min(int(spike_record_count), self.num)
        self.spike_neuron_ids = jnp.arange(self.spike_record_count, dtype=jnp.int32)
        self.enable_recording = self.num_record_steps > 0

        # --- 神经元模型 --------------------------------------------

        self.N = brainpy.state.LIFRef(
            self.num,
            V_rest=-60. * u.mV,
            V_th=-50. * u.mV,
            V_reset=-60. * u.mV,
            tau=20. * u.ms,
            tau_ref=5. * u.ms,
            V_initializer=braintools.init.Normal(-55., 2., unit=u.mV),
        )

        # --- 事件驱动通信 ------------------------------------------

        self.exc_conn = FixedNumConn(
            self.n_exc,
            self.num,
            conn_num=conn_num,
            conn_weight_base=0.6 * u.mS,
            homo=homo,
            seed=seed,
        )
        self.inh_conn = FixedNumConn(
            self.n_inh,
            self.num,
            conn_num=conn_num,
            conn_weight_base=6.7 * u.mS,
            homo=homo,
            seed=seed + 1,
        )

        # --- 突触与输出 --------------------------------------------

        # brainpy.state 负责真正的生物学突触和输出模型。
        self.exc_syn = brainpy.state.Expon(self.num, tau=5. * u.ms)
        self.inh_syn = brainpy.state.Expon(self.num, tau=10. * u.ms)

        self.exc_out = brainpy.state.COBA(E=0. * u.mV)
        self.inh_out = brainpy.state.COBA(E=-80. * u.mV)

        # 把 COBA 输出注册为突触后神经元的电流输入提供者。
        self.N.add_current_input('exc_coba', self.exc_out)
        self.N.add_current_input('inh_coba', self.inh_out)

    def init_state(self, *args, **kwargs):
        # --- 发放率统计 --------------------------------------------

        self.rate = brainstate.ShortTermState(u.math.zeros(self.num))

        # --- 记录缓冲区 --------------------------------------------

        if self.enable_recording:
            self.record_step = brainstate.ShortTermState(jnp.asarray(0, dtype=jnp.int32))
            self.spike_record = brainstate.ShortTermState(
                u.math.zeros((self.num_record_steps, self.spike_record_count), dtype=jnp.bool_)
            )

    def update(self, t, inp):
        """将网络向前推进一个生物学时间步。

        把 COBA 的工作流直接展开在 update() 中：

        1. 读取上一步的脉冲；
        2. 划分兴奋/抑制群体；
        3. 构造 brainevent 事件对象；
        4. 通过 ``event @ conn`` 传播事件；
        5. 更新突触电导；
        6. 把电导绑定到 COBA 输出；
        7. 让 LIFRef 完成电压积分并生成新的脉冲。
        """
        with brainstate.environ.context(t=t):
            # --- 读取上一步的脉冲 -----------------------------------

            spk = self.N.get_spike() != 0.

            # --- 划分兴奋/抑制群体 ----------------------------------

            exc_spk = spk[:self.n_exc]
            inh_spk = spk[self.n_exc:]

            # --- 构造 brainevent 事件对象 ----------------------------

            exc_event = brainevent.BinaryArray(exc_spk)
            inh_event = brainevent.BinaryArray(inh_spk)

            # --- 通过连接结构传播脉冲 --------------------------------
            # FixedNumConn.__rmatmul__ 内部会转调 brainevent.FixedPostNumConn。
            delta_g_exc = exc_event @ self.exc_conn
            delta_g_inh = inh_event @ self.inh_conn

            # --- 更新突触电导 ---------------------------------------

            g_exc = self.exc_syn(delta_g_exc)
            g_inh = self.inh_syn(delta_g_inh)

            # --- 将电导绑定到 COBA 输出 ------------------------------

            self.exc_out.bind_cond(g_exc)
            self.inh_out.bind_cond(g_inh)

            # --- 更新突触后神经元 -----------------------------------
            # LIFRef.update() 会调用 sum_current_inputs(inp, v)，因此上面注册的
            # 两个 COBA 输出会在电压积分时结合当前膜电位参与计算电流。
            # 之后 LIFRef 还会处理不应期并计算新的脉冲输出。
            self.N(inp)

            if self.enable_recording:
                # --- raster 图记录采样脉冲 ------------------
                step = self.record_step.value
                current_spike = u.math.asarray(self.N.get_spike() != 0, dtype=jnp.bool_)
                self.spike_record.value = self.spike_record.value.at[step].set(current_spike[self.spike_neuron_ids])
                self.record_step.value = step + 1

            self.rate.value += self.N.get_spike()
            return self.N.get_spike()


def make_run(
    scale: float = 1.0,
    duration: u.Quantity = 1e4 * u.ms,
    conn_num: Union[int, float] = 80,
    homo: bool = True,
    seed: int = 0,
    stimulus_current: u.Quantity = 20. * u.mA,
    spike_record_count: int = 100,
    return_recordings: bool = False,
):

    @brainstate.transform.jit
    def run():
        brainstate.random.seed(seed)

        with brainstate.environ.context(dt=0.1 * u.ms):
            times = u.math.arange(0. * u.ms, duration, brainstate.environ.get_dt())

        net = COBAEINet(
            scale=scale,
            conn_num=conn_num,
            homo=homo,
            seed=seed,
            num_record_steps=int(times.shape[0]) if return_recordings else 0,
            spike_record_count=spike_record_count,
        )
        net.init_all_states()

        def step_fn(t):
            net.update(t, stimulus_current)

        with brainstate.environ.context(dt=0.1 * u.ms):
            brainstate.transform.for_loop(step_fn, times)

        rate = net.rate.value.sum() / net.num / duration.to_decimal(u.second)
        if not return_recordings:
            return net.num, rate

        return (
            net.num,
            rate,
            to_decimal(times, u.ms),
            net.spike_record.value,
        )

    return run


if __name__ == '__main__':
    seed = 2026
    run = make_run(
        scale=10.0,
        duration=200. * u.ms,
        conn_num=80,
        seed=seed,
        return_recordings=True,
    )
    num, rate, time_ms, spike_record = jax.block_until_ready(run())
    print(f'COBA EI with explicit event @ conn: size={num}, firing rate={rate} Hz')
    plot_coba_raster(
        title='COBA EI with explicit event @ conn',
        num_neurons=int(num),
        firing_rate_hz=float(rate),
        time_ms=time_ms,
        spike_record=spike_record,
        output_path=THIS_DIR / 'COBA EI explicit.png',
    )
