import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import hilbert
import io
import segyio
import tempfile
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.ndimage import uniform_filter1d



RNG_STREAM_GEOLOGY = 1   # Монте-Карло: глубины, скорости, плотности
RNG_STREAM_TRENDS  = 2   # микрослоистость (тренд random)
RNG_STREAM_NOISE   = 3   # аддитивный шум трассы
RNG_STREAM_LATERAL = 4   # латеральные вариации глубин (random)


def make_rng(master_seed, stream_id, sub_id=0):
    """Независимый генератор PCG64. master_seed=None -> невоспроизводимо."""
    if master_seed is None:
        return np.random.default_rng()
    return np.random.default_rng(
        np.random.SeedSequence([int(master_seed), int(stream_id), int(sub_id)])
    )



def render_interactive_segy_viewer(sgy_buffer, dt_ms):
    """
    Интерактивный просмотрщик SEG-Y файлов (стиль Seisee).
    Параметры:
    ----------
    sgy_buffer : io.BytesIO        буфер с SEG-Y данными
    dt_ms : float                  интервал дискретизации в миллисекундах
    """
    #st.markdown("---")
    #st.subheader("Интерактивный просмотрщик SEG-Y")
    
    with tempfile.NamedTemporaryFile(suffix='.sgy', delete=False) as tmp_file:
        tmp_filename = tmp_file.name
        tmp_file.write(sgy_buffer.getvalue())
    
    try:
        with segyio.open(tmp_filename, ignore_geometry=True) as f:
            # Чтение всех данных
            traces = f.trace.raw[:]
            num_traces, num_samples = traces.shape
            
            # Ось времени (в секундах)
            time_axis = np.arange(num_samples) * (dt_ms / 1000.0)
            # Интервал временных маркеров — 100 мс (0.1 с)
            timeline_interval_s = 0.1
            timeline_color = "#FF0000"

            # Нормализация для отображения
            max_val = np.percentile(np.abs(traces), 98)
            if max_val == 0:
                max_val = 1
            traces_norm = traces / max_val


            st.subheader("Настройки отображения")
            
            col_mode1, col_mode2, col_mode3, col_mode4 = st.columns(4)
            
            with col_mode1:
                show_wiggle = st.checkbox("Wiggle", value=True, key="show_wiggle_seisee")
            with col_mode2:
                show_gray = st.checkbox("Gray", value=False, key="show_gray_seisee")
            with col_mode3:
                show_color = st.checkbox("Color", value=False, key="show_color_seisee")
            with col_mode4:
                show_timelines = st.checkbox("Timelines", value=True, key="show_timelines_seisee")
            
            col_set1, col_set2, col_set3 = st.columns(3)

            with col_set1:
                start_tr = st.number_input(
                    "Начальная трасса",
                    1, num_traces, 1,  # Начинаем с 1
                    key="start_tr_seisee"
                )
            with col_set2:
                end_tr = st.number_input(
                    "Конечная трасса",
                    min_value=start_tr,
                    max_value=num_traces,
                    value=start_tr,        # 1 трасса по умолчанию
                    key="end_tr_seisee"
                )
            with col_set3:
                gain = st.slider(
                    "Усиление (Gain)", 
                    0.1, 10.0, 1.0, 0.1,
                    key="gain_seisee"
                )

           
            fig = go.Figure()

            # Вычитаем 1, так как внутри Python индексы начинаются с 0
            trace_indices = np.arange(start_tr - 1, min(end_tr, num_traces))
            spacing = 1.0
            
            # Wiggle Trace
            if show_wiggle:
                for i, tr_idx in enumerate(trace_indices):
                    trace_data = traces_norm[tr_idx] * gain
                    x_offset = (start_tr + i) * spacing
                    fig.add_trace(go.Scatter(
                        x=x_offset + trace_data,
                        y=time_axis,
                        mode='lines',
                        line=dict(color='black', width=0.8),
                        name=f'Трасса {tr_idx + 1}',
                        hovertemplate=(
                            f'<b>Трасса:</b> {tr_idx + 1}<br>'
                            '<b>Время:</b> %{y:.3f} с<br>'
                            '<b>Амплитуда:</b> %{x:.4f}<br>'
                            '<extra></extra>'
                        ),
                        showlegend=False
                    ))
            
            # Gray
            if show_gray:
                z_data = np.clip(traces_norm * gain, -1, 1).T
                fig.add_trace(go.Heatmap(
                    z=z_data,
                    x=np.arange(min(end_tr, num_traces)),
                    y=time_axis,
                    colorscale='gray',
                    zmin=-1,
                    zmax=1,
                    hovertemplate=(
                        '<b>Трасса:</b> %{x}<br>'
                        '<b>Время:</b> %{y:.3f} с<br>'
                        '<b>Амплитуда:</b> %{z:.4f}<br>'
                        '<extra></extra>'
                    ),
                    showscale=False,
                    opacity=0.7
                ))
            
            # Color
            if show_color:
                z_data = np.clip(traces_norm * gain, -1, 1).T
                fig.add_trace(go.Heatmap(
                    z=z_data,
                    x=np.arange(min(end_tr, num_traces)),
                    y=time_axis,
                    colorscale='PuBu',
                    zmin=-1,
                    zmax=1,
                    hovertemplate=(
                        '<b>Трасса:</b> %{x}<br>'
                        '<b>Время:</b> %{y:.3f} с<br>'
                        '<b>Амплитуда:</b> %{z:.4f}<br>'
                        '<extra></extra>'
                    ),
                    showscale=True,
                    colorbar=dict(
                        title="Амплитуда",
                        thickness=15,
                        len=0.8,
                        tickfont=dict(color="#1E1B4B")
                    )
                ))
            
            # Timelines
            if show_timelines:
                timeline_times = np.arange(0, time_axis[-1] + timeline_interval_s, timeline_interval_s)
                for t_time in timeline_times:
                    fig.add_shape(
                        type="line",
                        x0=start_tr,
                        y0=t_time,
                        x1=min(end_tr, num_traces),
                        y1=t_time,
                        line=dict(color=timeline_color, width=1, dash="dash"),
                        opacity=0.5
                    )

            # Зум колёсиком
            fig.update_layout(
                title=f"SEG-Y Viewer (Трассы {start_tr} - {min(end_tr, num_traces)})",
                xaxis_title="Номер трассы",
                yaxis_title="Время (с)",
                height=700,
                yaxis=dict(autorange="reversed", fixedrange=False),
                xaxis=dict(showgrid=False, zeroline=False, fixedrange=False),
                hovermode='closest',
                dragmode='pan',
                # --- НОВЫЕ СТРОКИ ---
                plot_bgcolor='rgba(255, 255, 255, 0.3)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Segoe UI, sans-serif", color="#1E1B4B")
            )
            
            st.plotly_chart(
                fig, use_container_width=True,
                config={
                    'scrollZoom': True, 
                    'displayModeBar': True, 
                    'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
                    'displaylogo': False
                }
            )
            
            # Статистика
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                if st.button("Статистика разреза", key="stats_seisee"):
                    st.write(f"**Количество трасс:** {num_traces}")
                    st.write(f"**Отсчетов на трассу:** {num_samples}")
                    st.write(f"**Длительность записи:** {num_samples * dt_ms / 1000:.3f} с")
                    st.write(f"**Макс. амплитуда (до нормировки):** {max_val:.2f}")
                    st.write(f"**Средняя амплитуда:** {np.mean(np.abs(traces)):.2f}")
                    st.write(f"**RMS амплитуда:** {np.sqrt(np.mean(traces**2)):.2f}")
    
    finally:
        if os.path.exists(tmp_filename):
            os.unlink(tmp_filename)


def save_traces_to_sgy(traces, dt_ms, filename="synthetic_section.sgy", 
                       trace_numbers=None, title="Synthetic Section", metadata=None):
    """
    Сохранение массива трасс в SEG-Y файл.
    ----------
    traces : np.ndarray                                  массив трасс размером (num_traces, num_samples)
    dt_ms : float                                        интервал дискретизации в миллисекундах
    filename : str                                       имя выходного файла
    trace_numbers : list или np.ndarray, optional        номера трасс (если None, будут 1, 2, 3, ...)
    title : str                                          текстовое описание для заголовка
    ----------
    filename : str                                       имя созданного файла
    """
    
    num_traces, num_samples = traces.shape
    dt_us = int(dt_ms * 1000)
    
    # Создание спецификации файла
    spec = segyio.spec()
    spec.ilines = range(1, num_traces + 1)
    spec.xlines = [1]
    spec.samples = range(num_samples)
    spec.format = 5
    
    with segyio.create(filename, spec) as f:
        
        # Бинарный заголовок
        f.bin[segyio.BinField.Interval] = dt_us
        f.bin[segyio.BinField.Samples] = num_samples
        f.bin[segyio.BinField.Format] = 5
        
        # Текстовый заголовок
        text_header = []
        text_header.append(f"C 1 {title}")
        text_header.append(f"C 2 Created by synthetic seismic generator")
        text_header.append(f"C 3 Number of traces: {num_traces}")
        text_header.append(f"C 4 Samples per trace: {num_samples}")
        text_header.append(f"C 5 Sample interval: {dt_ms} ms ({dt_us} us)")
        text_header.append(f"C 6 Data format: IEEE 32-bit float")
        text_header.append(f"C 7 Date: {np.datetime64('today')}")

        if metadata:
            for k, v in metadata.items():
                text_header.append(f"C{len(text_header) + 1} {k}: {v}")
        
        while len(text_header) < 40:
            text_header.append(" " * 80)
        
        text_bytes = "\n".join(text_header)[:3200].encode('ascii', errors='ignore')
        f.text[0] = text_bytes.ljust(3200, b' ')
        
        # Трассы и заголовки
        for i in range(num_traces):
            trace_num = i + 1 if trace_numbers is None else trace_numbers[i]
            
            # Данные трассы
            f.trace[i] = traces[i].astype(np.float32)
            
            # Заголовок трассы
            f.header[i][segyio.TraceField.TraceNumber] = trace_num
            f.header[i][segyio.TraceField.TraceIdentifier] = 1
            f.header[i][segyio.TraceField.CDP] = trace_num
            f.header[i][segyio.TraceField.CDP_TRACE] = i + 1
            f.header[i][segyio.TraceField.TRACE_SEQUENCE_LINE] = i + 1
            f.header[i][segyio.TraceField.TRACE_SEQUENCE_FILE] = i + 1
    
    return filename






# КЛАССЫ ДЛЯ ГЕНЕРАЦИИ

class RickerWaveletGenerator:
    """Генератор вейвлета Рикера."""

    def __init__(self, wavelet_freq=30, dt=0.002, length=0.128):
        self.wavelet_freq = wavelet_freq
        self.dt = dt
        self.length = length
        self.wavelet_time, self.wavelet = self._create_ricker_wavelet()

    def _create_ricker_wavelet(self):
        t = np.arange(-self.length / 2, self.length / 2, self.dt)
        f = self.wavelet_freq
        tau = np.pi * f * t
        wavelet = (1 - 2 * tau ** 2) * np.exp(-tau ** 2)
        return t, wavelet

    def get_wavelet(self):
        return self.wavelet_time, self.wavelet


class ReflectionCoefficients:
    """Расчёт коэффициентов отражения."""

    def __init__(self, depths, velocities, densities):
        self.depths = np.array(depths)
        self.velocities = np.array(velocities)
        self.densities = np.array(densities)
        self.impedances = self.densities * self.velocities
        self.reflection_coeffs, self.two_way_times = self._compute_reflection()

    def _compute_reflection(self):
        R = []
        times = []
        cumulative = 0.0
        for i in range(len(self.depths)):
            Z_upper = self.impedances[i]
            Z_lower = self.impedances[i + 1]
            coeff = (Z_lower - Z_upper) / (Z_lower + Z_upper)
            R.append(coeff)
            if i == 0:
                thickness = self.depths[0]
            else:
                thickness = self.depths[i] - self.depths[i - 1]
            cumulative += 2 * thickness / self.velocities[i]
            times.append(cumulative)
        return np.array(R), np.array(times)

    def get_reflectivity_series(self, dt, total_time):
        num_samples = int(total_time / dt) + 1
        reflectivity = np.zeros(num_samples)
        for t, r in zip(self.two_way_times, self.reflection_coeffs):
            idx = int(round(t / dt))
            if idx < num_samples:
                reflectivity[idx] = r
        return reflectivity


class SeismicTraceGenerator:
    """Генератор синтетической трассы."""

    def __init__(self, wavelet_freq=30, dt=0.002, noise_level=0.0, amplitude=1000,
                 noise_seed=42, noise_per_trace=True):
        self.wavelet_freq = wavelet_freq
        self.dt = dt
        self.noise_level = noise_level
        self.amplitude = amplitude
        self.total_time = None
        self.time = None

        # шум: воспроизводимость и определение единиц
        self.noise_seed = noise_seed            # None -> невоспроизводимо
        self.noise_per_trace = noise_per_trace  # True: своя реализация на трассу
        self.last_noise_sigma = 0.0             # фактическая sigma (для отчёта)
        self.last_noise_snr_db = None
        self.last_crest_factor = None

        wavelet_gen = RickerWaveletGenerator(wavelet_freq=wavelet_freq, dt=dt, length=0.2)
        self.wavelet_time, self.wavelet = wavelet_gen.get_wavelet()

    def set_total_time(self, total_time):
        self.total_time = total_time
        self.time = np.arange(0, total_time, self.dt)

    def generate_from_reflectivity(self, reflectivity, trace_index=None):
        """
        Генерация трассы из временного ряда коэффициентов отражения.
        Свёртка с компенсацией задержки центрированного (zero-phase) вейвлета:
        пик вейвлета ставится точно на время коэффициента отражения.
        """
        n = len(reflectivity)
        trace_full = np.convolve(reflectivity, self.wavelet, mode='full')

        center = int(np.argmax(np.abs(self.wavelet)))

        trace = trace_full[center:center + n]

        # Страховка на случай короткого вейвлета/ряда
        if len(trace) < n:
            trace = np.pad(trace, (0, n - len(trace)), 'constant')

        trace = trace * self.amplitude

        self.last_noise_sigma = 0.0
        self.last_noise_snr_db = None

        rms_clean = float(np.sqrt(np.mean(trace ** 2)))
        peak_clean = float(np.max(np.abs(trace))) if n else 0.0
        self.last_crest_factor = (peak_clean / rms_clean) if rms_clean > 0 else None

        if self.noise_level > 0:
            # Нормировка по RMS
            sigma = float(self.noise_level * rms_clean)
            if sigma > 0:
                sub_id = trace_index if (self.noise_per_trace and trace_index is not None) else 0
                rng = make_rng(self.noise_seed, RNG_STREAM_NOISE, sub_id)
                trace = trace + rng.standard_normal(n) * sigma
                self.last_noise_sigma = sigma
                if rms_clean > 0:
                    self.last_noise_snr_db = float(20 * np.log10(rms_clean / sigma))

        return trace



# ГИБРИДНЫЙ ГЕНЕРАТОР

class HybridGenerator:
    """Гибридный генератор, объединяющий Монте-Карло и микрослоистость"""

    def __init__(self, wavelet_freq=30, dt=0.002, total_time=3.0, noise_level=0.0,
                 amplitude=1000, seed=42, noise_per_trace=True):
        self.wavelet_freq = wavelet_freq
        self.dt = dt
        self.total_time = total_time
        self.noise_level = noise_level
        self.amplitude = amplitude
        self.num_samples = int(total_time / dt) + 1
        self.time_axis = np.arange(0, total_time + dt, dt)[:self.num_samples]

        # воспроизводимость
        self.seed = seed
        self.noise_per_trace = noise_per_trace
        self.reset_random_streams()

        self.trace_gen = SeismicTraceGenerator(
            wavelet_freq=wavelet_freq,
            dt=dt,
            noise_level=noise_level,
            amplitude=amplitude,
            noise_seed=42,              # фиксированный seed шума
            noise_per_trace=noise_per_trace
        )
        self.trace_gen.set_total_time(total_time)


    def reset_random_streams(self):
        """Перезапуск ГПСЧ-потоков (геология/тренды/латераль) от self.seed."""
        self.rng_geology = make_rng(self.seed, RNG_STREAM_GEOLOGY)
        self.rng_trends = make_rng(self.seed, RNG_STREAM_TRENDS)
        self.rng_lateral = make_rng(self.seed, RNG_STREAM_LATERAL)


    def set_total_time(self, total_time):
        self.total_time = total_time
        self.num_samples = int(total_time / self.dt) + 1
        self.time_axis = np.arange(0, total_time + self.dt, self.dt)[:self.num_samples]
        self.trace_gen.set_total_time(total_time)


    @staticmethod
    def sample_geology(distributions, enforce_sort=True, rng=None):
        """Генерация одного случайного набора геологических параметров."""
        rng = np.random if rng is None else rng
        depths, velocities, densities = [], [], []

        for d in distributions.get('depths', []):
            dist_type = d.get('type', 'fixed')
            if dist_type == 'uniform':
                h = rng.uniform(d['low'], d['high'])
            elif dist_type == 'normal':
                h = rng.normal(d['mu'], d['sigma'])
            elif dist_type == 'lognormal':
                h = rng.lognormal(d['mu'], d['sigma'])
            else:
                h = d.get('value', 1000)
            depths.append(h)

        for v in distributions.get('velocities', []):
            dist_type = v.get('type', 'fixed')
            if dist_type == 'normal':
                val = rng.normal(v['mu'], v['sigma'])
            elif dist_type == 'uniform':
                val = rng.uniform(v['low'], v['high'])
            elif dist_type == 'lognormal':
                val = rng.lognormal(v['mu'], v['sigma'])
            else:
                val = v.get('value', 2500)
            velocities.append(max(val, 500))

        for r in distributions.get('densities', []):
            dist_type = r.get('type', 'fixed')
            if dist_type == 'normal':
                val = rng.normal(r['mu'], r['sigma'])
            elif dist_type == 'uniform':
                val = rng.uniform(r['low'], r['high'])
            elif dist_type == 'lognormal':
                val = rng.lognormal(r['mu'], r['sigma'])
            else:
                val = r.get('value', 2200)
            densities.append(max(val, 1500))

        depths = np.array(depths)
        if enforce_sort and len(depths) > 1:
            depths = np.sort(depths)
        return depths, np.array(velocities), np.array(densities)


    def _get_deterministic_model(self, distributions):
        """Получает детерминированную модель (средние значения параметров)."""
        depths = []
        for d in distributions.get('depths', []):
            if d.get('type') == 'uniform':
                depths.append((d['low'] + d['high']) / 2)
            elif d.get('type') == 'normal':
                depths.append(d['mu'])
            else:
                depths.append(d.get('value', 1000))

        velocities = []
        for v in distributions.get('velocities', []):
            if v.get('type') == 'normal':
                velocities.append(v['mu'])
            elif v.get('type') == 'uniform':
                velocities.append((v['low'] + v['high']) / 2)
            else:
                velocities.append(v.get('value', 2500))

        densities = []
        for r in distributions.get('densities', []):
            if r.get('type') == 'normal':
                densities.append(r['mu'])
            elif r.get('type') == 'uniform':
                densities.append((r['low'] + r['high']) / 2)
            else:
                densities.append(r.get('value', 2200))

        return np.array(depths), np.array(velocities), np.array(densities)

    def _compute_reflectivity_with_trends(self, depths, velocities, densities, layer_trends):
        """Расчёт коэффициентов отражения с учётом микрослоистости внутри каждого слоя."""
        reflectivity = np.zeros(self.num_samples)

        for i in range(len(depths) + 1):
            if i == 0: 
                top = 0
            else:      
                top = depths[i - 1]

            if i == len(depths):
                if len(depths) > 0:
                    bottom = depths[-1] + 100
                else:
                    continue
            else:
                bottom = depths[i]

            if bottom - top <= 0:
                continue

            V0 = velocities[i]
            rho0 = densities[i]

            if i < len(layer_trends):
                trend = layer_trends[i]
            else:
                trend = {'type': 'none'}

            if trend.get('type') == 'none':
                continue

            num_sublayers = 80
            z_micro = np.linspace(top, bottom, num_sublayers + 1)

            if trend.get('type') == 'linear':
                k = trend.get('k', 100)
                V_micro = V0 + k * (z_micro - top)
                rho_micro = rho0 + 0.1 * k * (z_micro - top)
            elif trend.get('type') == 'sinusoidal':
                A = trend.get('A', 150)
                L = trend.get('L', 50)
                V_micro = V0 + A * np.sin(2 * np.pi * (z_micro - top) / L)
                rho_micro = rho0 + 10 * np.sin(2 * np.pi * (z_micro - top) / L)
            elif trend.get('type') == 'random':
                sigma = trend.get('sigma', 50)
                noise = self.rng_trends.normal(0, sigma, len(z_micro))
                window = 5
                kernel = np.ones(window) / window
                noise_smooth = np.convolve(noise, kernel, mode='same')
                V_micro = V0 + noise_smooth
                rho_micro = rho0 + 0.1 * noise_smooth
            else:
                continue

            V_micro = np.clip(V_micro, 500, 8000)
            rho_micro = np.clip(rho_micro, 1500, 3500)

            Z_micro = V_micro * rho_micro

            for j in range(len(Z_micro) - 1):
                if Z_micro[j] > 0 and Z_micro[j + 1] > 0:
                    R = (Z_micro[j + 1] - Z_micro[j]) / (Z_micro[j + 1] + Z_micro[j])
                else:
                    R = 0
                if abs(R) > 0.99:
                    R = np.sign(R) * 0.99

                avg_v = np.mean(V_micro[:j + 2])
                t = 2 * (z_micro[j + 1] - top) / avg_v + 2 * top / V0
                idx = int(round(t / self.dt))
                if idx < self.num_samples:
                    reflectivity[idx] += R

        return reflectivity

    def generate_trace(self, distributions, layer_trends,
                       use_mc=True, use_trends=True,
                       seed=42, verbose=False, trace_index=None):
        """Генерация одной трассы с учетом обоих эффектов. seed здесь принудительно перезапускает потоки."""
        if seed is not None:                 # явный перезапуск (для совместимости)
            self.seed = seed
            self.reset_random_streams()

        if use_mc:
            depths, velocities, densities = self.sample_geology(
                distributions, rng=self.rng_geology
            )
        else:
            depths, velocities, densities = self._get_deterministic_model(distributions)

        if use_trends:
            reflectivity = self._compute_reflectivity_with_trends(
                depths, velocities, densities, layer_trends
            )
        else:
            rc = ReflectionCoefficients(depths, velocities, densities)
            reflectivity = rc.get_reflectivity_series(self.dt, self.total_time)

        trace = self.trace_gen.generate_from_reflectivity(reflectivity, trace_index=trace_index)

        # Обрезаем до нужной длины
        if len(trace) > self.num_samples:
            trace = trace[:self.num_samples]
        elif len(trace) < self.num_samples:
            pad_len = self.num_samples - len(trace)
            trace = np.pad(trace, (0, pad_len), 'constant')

        mode = "Детерминированная модель"
        if use_mc and use_trends:
            mode = "ГИБРИД (Монте-Карло + Микрослоистость)"
        elif use_mc:
            mode = "Только Монте-Карло"
        elif use_trends:
            mode = "Только микрослоистость"
        else:
            mode = "Детерминированная модель"

        return {
            'trace': trace,
            'time_axis': self.time_axis,
            'depths': depths,
            'velocities': velocities,
            'densities': densities,
            'mode': mode,
            'reflectivity': reflectivity
        }
    

    def generate_section_with_lateral_variations(self, depths_base, velocities, densities, 
                                             horizon_index=0, variation_amplitude=50, 
                                             variation_type='sinusoidal', num_traces=100,
                                             use_mc=False, use_trends=False,
                                             distributions=None, layer_trends=None):
        """
        Генерация синтетического разреза с латеральными изменениями.
        """
        num_samples = self.num_samples
        time_axis = self.time_axis
        
        # Массив глубин для каждой трассы
        x_positions = np.arange(num_traces)
        
        # Генерация вариаций глубины
        if variation_type == 'sinusoidal':
            variation = variation_amplitude * np.sin(2 * np.pi * x_positions / num_traces)
        elif variation_type == 'linear':
            variation = variation_amplitude * (2 * x_positions / num_traces - 1)
        elif variation_type == 'random':
            variation = self.rng_lateral.standard_normal(num_traces) * variation_amplitude / 2
            variation = uniform_filter1d(variation, size=5)
        else:
            variation = np.zeros(num_traces)
        
        # Глубины для каждой трассы
        depths_array = []
        traces = []
        
        for i in range(num_traces):
            # Копия базовых глубин
            depths_i = depths_base.copy()
            # Изменение выбранного горизонта
            depths_i[horizon_index] = depths_base[horizon_index] + variation[i]
            depths_array.append(depths_i[horizon_index])
            
            # Генерация трассы с использованием гибридного подхода
            if use_mc and distributions is not None:
                # Монте-Карло: случайные параметры для каждой трассы
                mc_depths, mc_velocities, mc_densities = self.sample_geology(distributions, rng=self.rng_geology)
                # Корректируем глубину с учетом латеральных изменений
                mc_depths[horizon_index] = mc_depths[horizon_index] + variation[i]
                
                if use_trends and layer_trends is not None:
                    reflectivity = self._compute_reflectivity_with_trends(
                        mc_depths, mc_velocities, mc_densities, layer_trends
                    )
                else:
                    rc = ReflectionCoefficients(mc_depths, mc_velocities, mc_densities)
                    reflectivity = rc.get_reflectivity_series(self.dt, self.total_time)
            else:
                # Детерминированный режим с латеральными изменениями
                if use_trends and layer_trends is not None:
                    reflectivity = self._compute_reflectivity_with_trends(
                        depths_i, velocities, densities, layer_trends
                    )
                else:
                    rc = ReflectionCoefficients(depths_i, velocities, densities)
                    reflectivity = rc.get_reflectivity_series(self.dt, self.total_time)
            
            # Генерация трассы
                trace = self.trace_gen.generate_from_reflectivity(reflectivity, trace_index=i)
            
            # Обрезаем до нужной длины
            if len(trace) > num_samples:
                trace = trace[:num_samples]
            elif len(trace) < num_samples:
                pad_len = num_samples - len(trace)
                trace = np.pad(trace, (0, pad_len), 'constant')
            
            traces.append(trace)
        
        traces = np.array(traces)
        depths_array = np.array(depths_array)
        
        return traces, time_axis, depths_array

def run_seismic_app():

        #st.set_page_config(page_title="Генератор сейсмических трасс", layout="wide")
    st.title("Генератор синтетических сейсмических трасс")
    st.markdown("Настройте параметры геологической модели и получите синтетическую трассу в реальном времени.")

  
    
    if st.sidebar.button("Вернуться на главную", use_container_width=True, key="btn_back_seis"):
        st.session_state.current_page = 'home'
        st.rerun()


    #  БОКОВАЯ ПАНЕЛЬ С ПАРАМЕТРАМИ
    st.sidebar.header("⚙️ Параметры модели")

    # # ЧЕКБОКСЫ ДЛЯ ГИБРИДНОГО ГЕНЕРАТОРА
    # st.sidebar.subheader("Режимы генерации")
    # use_mc = st.sidebar.checkbox("Учитывать неопределённость (Монте-Карло)", value=False)
    # use_trends = st.sidebar.checkbox("Учитывать неоднородность слоёв", value=False)
    # enable_lateral = st.sidebar.checkbox("Включить латеральные изменения", value=False)

    # Длина трассы
    st.sidebar.subheader("Параметры трассы")
    # Количество горизонтов
    num_horizons = st.sidebar.slider("Количество отражающих горизонтов", 1, 20, 3)
    # Параметры дискретизации
    dt = st.sidebar.number_input(
        "Интервал дискретизации dt (мс)",
        min_value=0.1, max_value=8.0, value=1.0, step=0.1,   # ← расширен диапазон вниз до 0.1 мс
        help=(
            "Шаг дискретизации по времени. Определяет частоту Найквиста "
            "f_N = 1/(2·dt) и максимальную корректно воспроизводимую частоту.\n\n"
            "Критерий качества: dt ≤ 1/(5·f_dom), где f_dom — доминирующая "
            "частота вейвлета Рикера. При dt = 0.5 мс допустимо f_dom ≤ 400 Гц; "
            "при f_dom = 30 Гц достаточно dt ≤ 6.7 мс.\n\n"
            "Рекомендуемые значения:\n"
            "• 0.5 мс (f_N = 1000 Гц) - стандарт съёмки высокого разрешения;\n"
            "• 1.0 мс (f_N = 500 Гц) - стандарт морской/наземной сейсмики;\n"
            "• 2.0–4.0 мс (f_N = 125–250 Гц) - региональные исследования."
        )
    ) / 1000
    
    # Длительность записи (до 5 секунд)
    total_time = st.sidebar.number_input("Длительность записи (с)",
                                        min_value=0.5, max_value=5.0, value=2.0)

    use_mc = False
    use_trends = False
    enable_lateral = False 

    # Латеральные изменения
    # if enable_lateral:
    #     horizon_to_vary = st.sidebar.selectbox(
    #         "Горизонт для изменения",
    #         options=list(range(1, num_horizons + 1)),
    #         format_func=lambda x: f"Горизонт {x}",
    #         index=0
    #     )
    #     variation_type = st.sidebar.selectbox(
    #         "Тип изменения",
    #         ['sinusoidal', 'linear', 'random'],
    #         index=0
    #     )
    #     variation_amplitude = st.sidebar.slider(
    #         "Амплитуда изменения (м)",
    #         min_value=0, max_value=500, value=50, step=10
    #     )

    # Параметры вейвлета
    wavelet_freq = st.sidebar.slider("Частота вейвлета (Гц)", 1, 500, 30)



    # Контроль dt (ориентир dt ≲ 1/(5·f))
    dt_max_s = 1.0 / (5.0 * wavelet_freq)          # максимальный допустимый dt (с)
    dt_max_ms = dt_max_s * 1000.0                  # в мс
    nyquist_hz = 1.0 / (2.0 * dt)                  # частота Найквиста
    samples_per_half_period = 1.0 / (2.0 * wavelet_freq * dt)

    if dt > dt_max_s:
        st.error(
            f"**Нарушен критерий дискретизации.**\n\n"
            f"Текущий шаг dt = {dt*1000:.2f} мс, допустимый - не более "
            f"**{dt_max_ms:.2f} мс** (из условия dt ≤ 1/(5·f_dom) при f_dom = {wavelet_freq} Гц).\n\n"
            f"• Частота Найквиста: {nyquist_hz:.1f} Гц\n"
            f"• Отсчётов на половину периода вейвлета: "
            f"{samples_per_half_period:.2f} (требуется ≥ 5)\n\n"
            f"При таком dt форма вейвлета Рикера искажается, пиковая амплитуда "
            f"занижается, в спектре появляются численные артефакты. "
            f"Уменьшите dt или уменьшите частоту вейвлета."
        )
    elif samples_per_half_period < 8:
        st.warning(
            f"Шаг дискретизации dt = {dt*1000:.2f} мс формально допустим "
            f"(≤ {dt_max_ms:.2f} мс), но отсчётов на половину периода вейвлета "
            f"всего {samples_per_half_period:.2f} (рекомендуется ≥ 8 для "
            f"высококачественной дискретизации). Частота Найквиста: {nyquist_hz:.1f} Гц."
        )
    else:
        st.caption(
            f"Дискретизация: dt = {dt*1000:.2f} мс, f_N = {nyquist_hz:.1f} Гц, "
            f"отсчётов на полупериод вейвлета = {samples_per_half_period:.1f}"
        )


    # Уровень шума
    st.sidebar.subheader("Шум")
    noise_std = st.sidebar.slider(
        "Уровень шума λ (доля RMS трассы)", 0.0, 1.0, 0.0, 0.01,
        help="σ шума = λ × RMS чистой трассы."
    )
    noise_per_trace = st.sidebar.checkbox(
        "Независимый шум по трассам", value=True,
        help="При выключении одна и та же реализация шума на всех трассах."
    )


    # Амплитуда
    amplitude = st.sidebar.slider(
        "Амплитуда A (у.е.)", 50, 10000, 1000,
        help=(
            "Масштабный множитель, переводящий безразмерные коэффициенты "
            "отражения R в условные единицы записи: s(t) = A · (R * w)(t).\n\n"
            "Единицы измерения - условные (у.е.), не привязаны к физическим "
            "величинам. Значение A=1000 выбрано для удобства визуализации;"
            "изменение A пропорционально меняет и сигнал, и абсолютный"
            "уровень шума, поэтому отношение сигнал/шум (SNR) от A не зависит.\n\n"            
            "Физический смысл A в реальной съёмке - совокупный коэффициент, "
            "включающий энергию источника, чувствительность приёмника, "
            "геометрическое расхождение и коэффициент усиления записи."
        )
    )
    # Количество трасс
    num_traces_to_generate = st.sidebar.number_input(
        "Количество трасс для генерации",
        min_value=1,
        max_value=50000,
        value=100,
        step=1
    ) #help="Количество синтетических трасс для генерации (для вертикального отображения)"

    # ГЕОЛОГИЧЕСКАЯ МОДЕЛЬ
    st.sidebar.subheader("Геологическая модель")

    MAX_DEPTH = 12000


    def generate_default_values(num_horizons):
        """Генерирует значения по умолчанию для заданного количества горизонтов"""
        depths = []
        velocities = []
        densities = []

        depths.append(300)
        velocities.append(1000)
        densities.append(2200)

        for i in range(num_horizons):
            depth = 100 + (i + 1) * ((MAX_DEPTH - 1000) // num_horizons)
            depth = min(depth, MAX_DEPTH - 200)
            depths.append(depth)

            vel = 2200 + (i + 1) * 150
            velocities.append(min(vel, 6000))

            rho = 2200 + (i + 1) * 60
            densities.append(min(rho, 3500))

        return depths, velocities, densities


    default_depths, default_velocities, default_densities = generate_default_values(20)

    depths = []
    velocities = []
    densities = []

    # Слой 1
    velocities.append(st.sidebar.number_input(
        "Скорость верхнего слоя (м/с)",
        min_value=500, max_value=6000, value=default_velocities[0]
    ))
    densities.append(st.sidebar.number_input(
        "Плотность верхнего слоя (кг/м³)",
        min_value=1500, max_value=3500, value=default_densities[0]
    ))

    # Горизонты и слои
    layer_trends = []
    for i in range(num_horizons):
        st.sidebar.markdown(f"---")
        st.sidebar.markdown(f"**Горизонт {i + 1}**")

        depth_val = default_depths[i + 1] if i + 1 < len(default_depths) else 500 + i * 500
        depth = st.sidebar.number_input(
            f"Глубина границы между слоями {i + 1} и {i + 2} (м)",
            min_value=100, max_value=MAX_DEPTH,
            value=depth_val
        )
        depths.append(depth)

        v_val = default_velocities[i + 1] if i + 1 < len(default_velocities) else 2000 + (i + 1) * 300
        v = st.sidebar.number_input(
            f"Скорость слоя {i + 2} (м/с)",
            min_value=500, max_value=6000, value=v_val
        )
        velocities.append(v)

        rho_val = default_densities[i + 1] if i + 1 < len(default_densities) else 2200 + i * 100
        rho = st.sidebar.number_input(
            f"Плотность слоя {i + 2} (кг/м³)",
            min_value=1500, max_value=3500, value=rho_val
        )
        densities.append(rho)

        # Тренды для каждого слоя
        if use_trends:
            st.sidebar.markdown(f"**Тренд слоя {i + 1}**")
            trend_type = st.sidebar.selectbox(
                f"Тип тренда {i + 1}",
                ['none', 'linear', 'sinusoidal', 'random'],
                index=0,
                key=f"trend_{i}"
            )
            if trend_type != 'none':
                trend_params = {}
                if trend_type == 'linear':
                    trend_params['k'] = st.sidebar.number_input(f"Градиент k {i + 1}", 10, 500, 100, key=f"k_{i}")
                elif trend_type == 'sinusoidal':
                    trend_params['A'] = st.sidebar.number_input(f"Амплитуда A {i + 1}", 10, 500, 150, key=f"A_{i}")
                    trend_params['L'] = st.sidebar.number_input(f"Период L {i + 1}", 10, 200, 50, key=f"L_{i}")
                elif trend_type == 'random':
                    trend_params['sigma'] = st.sidebar.number_input(f"Sigma {i + 1}", 10, 200, 50, key=f"sigma_{i}")
                layer_trends.append({'type': trend_type, **trend_params})
            else:
                layer_trends.append({'type': 'none'})
        else:
            # Если микрослоистость выключена, добавляем пустые тренды
            layer_trends.append({'type': 'none'})

    if depths != sorted(depths):
        st.error("Проверьте корректность введённых параметров (глубины должны возрастать).")

    # ГЕНЕРАЦИЯ И ОТОБРАЖЕНИЕ
    try:
        # Инициализация и генерация базовой трассы
        seed = 42 # seed на всё

        hybrid_gen = HybridGenerator(
            wavelet_freq=wavelet_freq,
            dt=dt,
            total_time=total_time,
            noise_level=noise_std,
            amplitude=amplitude,
            seed=seed,
            noise_per_trace=noise_per_trace
        )
        
        distributions = {
            'velocities': [{'type': 'normal', 'mu': v, 'sigma': v * 0.05} for v in velocities],
            'densities': [{'type': 'normal', 'mu': r, 'sigma': r * 0.03} for r in densities],
            'depths': [{'type': 'uniform', 'low': d * 0.9, 'high': d * 1.1} for d in depths]
        }
        
        result = hybrid_gen.generate_trace(
            distributions, layer_trends,
            use_mc=use_mc, use_trends=use_trends,
            trace_index=0
        )
        trace = result['trace']
        time_axis = result['time_axis']
        mode = result['mode']
        
        st.header("Результат генерации")
        #st.info(f"Режим: **{mode}** | Длина трассы: {len(trace)} отсчетов | Время записи: {time_axis[-1]:.2f} с") когда вернем режимы
        st.info(f"Длина трассы: {len(trace)} отсчетов | Время записи: {time_axis[-1]:.2f} с")


        tg = hybrid_gen.trace_gen
        # if tg.last_noise_sigma > 0:
        #     snr_txt = f"{tg.last_noise_snr_db:.1f} дБ" if tg.last_noise_snr_db is not None else "—"
        #     cf_txt = f"{tg.last_crest_factor:.2f}" if tg.last_crest_factor else "—"
        #     st.caption(
        #         f"Шум: λ={noise_std:g}, σ={tg.last_noise_sigma:.4g} ед. ампл., "
        #         f"SNR(RMS)={snr_txt}, crest-factor={cf_txt}, "
        #         f"seed шума=42, независимый по трассам: {'да' if noise_per_trace else 'нет'}"
        #     )


        # Генерация данных ансамбля трасс 
        traces_ensemble = None
        if num_traces_to_generate > 1:
            with st.spinner(f"Генерация {num_traces_to_generate} трасс..."):
                if enable_lateral:
                    horizon_idx = horizon_to_vary - 1
                    traces_ensemble, time_axis_ensemble, depths_varied = hybrid_gen.generate_section_with_lateral_variations(
                        depths_base=result['depths'],
                        velocities=result['velocities'],
                        densities=result['densities'],
                        horizon_index=horizon_idx,
                        variation_amplitude=variation_amplitude,
                        variation_type=variation_type,
                        num_traces=num_traces_to_generate,
                        use_mc=use_mc,
                        use_trends=use_trends,
                        distributions=distributions if use_mc else None,
                        layer_trends=layer_trends if use_trends else None
                    )
                    st.info(f"Латеральные изменения: {variation_type}, амплитуда {variation_amplitude} м, горизонт {horizon_to_vary}")
                else:
                    traces_list = []
                    for i in range(num_traces_to_generate):
                        if use_mc:
                            depths_i, velocities_i, densities_i = HybridGenerator.sample_geology(distributions)
                            if use_trends:
                                layer_trends_i = []
                                for trend in layer_trends:
                                    trend_i = trend.copy()
                                    if trend['type'] == 'linear':
                                        trend_i['k'] = trend['k'] * (1 + hybrid_gen.rng_trends.standard_normal() * 0.1)
                                    elif trend['type'] == 'sinusoidal':
                                        trend_i['A'] = trend['A'] * (1 + hybrid_gen.rng_trends.standard_normal() * 0.1)
                                        trend_i['L'] = trend['L'] * (1 + hybrid_gen.rng_trends.standard_normal() * 0.1)
                                    elif trend['type'] == 'random':
                                        trend_i['sigma'] = trend['sigma'] * (1 + hybrid_gen.rng_trends.standard_normal() * 0.1)
                                    layer_trends_i.append(trend_i)
                            else:
                                layer_trends_i = layer_trends
                            result_i = hybrid_gen.generate_trace(
                                distributions, layer_trends_i,
                                use_mc=use_mc, use_trends=use_trends, trace_index=i
                            )
                        else:
                            result_i = hybrid_gen.generate_trace(
                                distributions, layer_trends,
                                use_mc=use_mc, use_trends=use_trends, trace_index=i
                            )
                        traces_list.append(result_i['trace'])
                    traces_ensemble = np.array(traces_list)

        # Создание буфера SEG-Y и вызов интерактивного просмотрщика
        sgy_buffer = None
        if traces_ensemble is not None and len(traces_ensemble) > 0:
            with tempfile.NamedTemporaryFile(suffix='.sgy', delete=False) as tmp_file:
                tmp_filename = tmp_file.name
            try:
                save_traces_to_sgy(
                    traces=traces_ensemble,
                    dt_ms=dt * 1000,
                    filename=tmp_filename,
                    title=f"Синтетический разрез ({mode})",
                    metadata={
                        'SEED': seed, 'NOISE_LEVEL': noise_std,
                        'NOISE_PER_TRACE': noise_per_trace, 'NOISE_SIGMA': tg.last_noise_sigma,
                        'NOISE_SEED': 42,
                        'WAVELET_FREQ_HZ': wavelet_freq, 'AMPLITUDE': amplitude,
                        'RNG': 'numpy PCG64 / SeedSequence([seed,stream,trace])'
                    }
                )
                with open(tmp_filename, 'rb') as f:
                    sgy_buffer = io.BytesIO(f.read())
            finally:
                if os.path.exists(tmp_filename):
                    os.unlink(tmp_filename)
            
            # Интерактивный просотрщик
            render_interactive_segy_viewer(sgy_buffer, dt_ms=dt * 1000)

                # График вариаций глубин (если включен)
        if enable_lateral and 'depths_varied' in locals():
            st.subheader("Вариации глубин горизонта")
            fig_var, ax_var = plt.subplots(figsize=(12, 4))
            ax_var.plot(np.arange(len(depths_varied)), depths_varied, 'b-', linewidth=2)
            ax_var.axhline(y=result['depths'][horizon_idx], color='r', linestyle='--', label=f'Базовое значение: {result["depths"][horizon_idx]:.1f} м')
            ax_var.set_xlabel('Номер трассы')
            ax_var.set_ylabel('Глубина (м)')
            ax_var.set_title(f'Изменение глубины горизонта {horizon_to_vary} ({variation_type})')
            ax_var.grid(True, alpha=0.3)
            ax_var.legend()
            st.pyplot(fig_var)
            plt.close(fig_var)
        
        st.markdown("---")
        st.subheader("Детальный анализ базовой трассы")

        # --- НАСТРОЙКИ ОТОБРАЖЕНИЯ (над графиком, для сопоставимости скриншотов) ---
        col_scale1, col_scale2, col_scale3, col_scale4 = st.columns([2, 1, 1, 1])
        with col_scale1:
            fix_amp_scale = st.checkbox(
                "Фиксировать масштаб амплитуд",
                value=False,
                key="fix_amp_scale",
                help=(
                    "Если включено, ось Y на графиках трассы и огибающей "
                    "принимает фиксированные пределы min/max. "
                    "Пригодится для сопоставления скриншотов при разных параметрах."
                )
            )
        with col_scale2:
            amp_min = st.number_input(
                "min", value=-1500.0, step=100.0,
                disabled=not fix_amp_scale, key="amp_min"
            )
        with col_scale3:
            amp_max = st.number_input(
                "max", value=1500.0, step=100.0,
                disabled=not fix_amp_scale, key="amp_max"
            )
        with col_scale4:
            st.write("")  # отступ для выравнивания
            if fix_amp_scale:
                if amp_min >= amp_max:
                    st.error("min ≥ max")
                else:
                    st.caption(f"Диапазон: [{amp_min:.0f}; {amp_max:.0f}]")

        # Основной график одиночной трассы
        fig, ax = plt.subplots(figsize=(11, 4))



        # Основной график одиночной трассы
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(time_axis, trace, 'b-', linewidth=1.5, label='Синтетическая трасса')
        rc = ReflectionCoefficients(result['depths'], result['velocities'], result['densities'])
        for i, t in enumerate(rc.two_way_times):
            if t < time_axis[-1]:
                ax.axvline(x=t, color='red', linestyle='--', alpha=0.7, label=f'Горизонт {i + 1}' if i == 0 else "")
        ax.set_xlabel('Время (с)')
        ax.set_ylabel('Амплитуда')
        #ax.set_title(f'Синтетическая сейсмическая трасса ({mode})') когда вернем режимы
        ax.set_title(f'Синтетическая сейсмическая трасса')
        ax.grid(True)
        ax.legend()
        if fix_amp_scale and amp_min < amp_max:
            ax.set_ylim(amp_min, amp_max)
        st.pyplot(fig)
        plt.close(fig)


        # Вейвлет и коэффициенты
        col1, col2 = st.columns(2)
        with col1:
            wav_time, wav_vals = hybrid_gen.trace_gen.wavelet_time, hybrid_gen.trace_gen.wavelet
            fig2, ax2 = plt.subplots(figsize=(4, 2))
            ax2.plot(wav_time, wav_vals)
            ax2.set_title(f'Вейвлет Рикера, f={wavelet_freq} Гц')
            ax2.set_xlabel('Время (с)')
            ax2.set_ylabel('Амплитуда')
            ax2.grid(True)
            st.pyplot(fig2)
            plt.close(fig2)
        with col2:
            fig3, ax3 = plt.subplots(figsize=(6, 3))
            times_show = [t for t in rc.two_way_times if t < time_axis[-1]]
            coeffs_show = rc.reflection_coeffs[:len(times_show)]
            if len(times_show) > 0:
                ax3.stem(times_show, coeffs_show, linefmt='r-', markerfmt='ro', basefmt='k-')
            ax3.set_title('Коэффициенты отражения')
            ax3.set_xlabel('Время (с)')
            ax3.set_ylabel('R')
            ax3.grid(True)
            st.pyplot(fig3)
            plt.close(fig3)

        # Спектр
        st.markdown("---")
        st.subheader("Спектральный анализ")
        col3, col4 = st.columns(2)
        with col3:
            fig4, ax4 = plt.subplots(figsize=(6, 3))
            freq = np.fft.rfftfreq(len(trace), d=dt)
            spectrum = np.abs(np.fft.rfft(trace))
            ax4.plot(freq, spectrum)
            ax4.set_xlim(0, 100)
            ax4.set_xlabel('Частота (Гц)')
            ax4.set_ylabel('Амплитуда')
            ax4.set_title('Амплитудный спектр')
            ax4.grid(True)
            st.pyplot(fig4)
            plt.close(fig4)
        with col4:
            analytic = hilbert(trace)
            envelope = np.abs(analytic)
            fig5, ax5 = plt.subplots(figsize=(6, 3))
            ax5.plot(time_axis, envelope)
            ax5.set_title('Огибающая трассы')
            ax5.set_xlabel('Время (с)')
            ax5.set_ylabel('Амплитуда')
            ax5.grid(True)
            if fix_amp_scale and amp_min < amp_max:
                ax5.set_ylim(amp_min, amp_max)
            st.pyplot(fig5)
            plt.close(fig5)

        # Таблицы
        st.markdown("---")
        st.subheader("Параметры модели")
        model_data = []
        for i in range(len(result['depths']) + 1):
            model_data.append({
                "Слой": i,
                "V (м/с)": result['velocities'][i],
                "ρ (кг/м³)": result['densities'][i],
                "Z (ρ·V)": result['velocities'][i] * result['densities'][i]
            })
        st.table(model_data)
        
        boundaries_data = []
        for i in range(len(result['depths'])):
            if rc.two_way_times[i] < time_axis[-1]:
                boundaries_data.append({
                    "Горизонт": i + 1,
                    "Глубина (м)": result['depths'][i],
                    "Время (с)": f"{rc.two_way_times[i]:.3f}",
                    "R": f"{rc.reflection_coeffs[i]:.4f}"
                })
        if boundaries_data:
            st.table(boundaries_data)

        # Экспорт
        st.markdown("---")
        st.subheader("💾 Экспорт")
        df = pd.DataFrame({"Время (с)": time_axis, "Амплитуда": trace})
        csv = df.to_csv(index=False)
        st.download_button("Скачать трассу (CSV)", csv, "trace.csv", "text/csv")
        
        np_buffer = io.BytesIO()
        np.save(np_buffer, trace)
        st.download_button("Скачать трассу (NPY)", np_buffer.getvalue(), "trace.npy", "application/octet-stream")
        
        # Кнопка скачивания SEG-Y (используем уже созданный буфер)
        if sgy_buffer is not None:
            sgy_buffer.seek(0) # Сбрасываем курсор в начало для корректного скачивания
            st.download_button(
                label="Скачать все трассы SEG-Y",
                data=sgy_buffer.getvalue(),
                file_name="generated_traces.sgy",
                mime="application/octet-stream"
            )

    except Exception as e:
        st.error(f"Ошибка: {e}")
        st.markdown("Проверьте корректность введённых параметров (глубины должны возрастать).")