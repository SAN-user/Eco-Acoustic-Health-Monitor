"""
Eco-Acoustic Health Monitor - Experimental Avian Bioacoustic Segmenter
NOTE: This is an isolated experimental module for Phase 3 evaluation.
It is NOT imported or called by production inference code.

Implements three segmentation paradigms:
1. Method A: Fixed 5.0-second window, 2.5-second hop (Baseline).
2. Method B: Avian Bioacoustic Event Detection (AED):
   - Configurable Butterworth bandpass filter (e.g., 800Hz-7000Hz or 1500Hz-6500Hz).
   - Adaptive short-term energy tracking relative to local background noise floor.
   - Minimum call duration constraint (rejects impulsive clicks < 150ms).
   - Call-centered window extraction.
3. Method C: Adaptive Spectral-Flux & Prominence Event Segmentation:
   - Positive half-wave rectified spectral flux tracking on STFT spectrogram.
   - Peak prominence onset detection for sudden bioacoustic transients.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from scipy import signal
import librosa


class AvianBioacousticSegmenter:
    """
    Experimental avian event detection and segmentation framework.
    All parameters are strictly configurable and calibrated on training data.
    """

    def __init__(
        self,
        sr: int = 16000,
        window_sec: float = 5.0,
        hop_sec: float = 2.5,
        bandpass_low: float = 800.0,
        bandpass_high: float = 7000.0,
        min_event_duration_sec: float = 0.15,
        merge_tolerance_sec: float = 0.50,
        energy_snr_db: float = 6.0,
        flux_prominence_percentile: float = 85.0
    ):
        self.sr = sr
        self.window_sec = window_sec
        self.hop_sec = hop_sec
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.min_event_duration_sec = min_event_duration_sec
        self.merge_tolerance_sec = merge_tolerance_sec
        self.energy_snr_db = energy_snr_db
        self.flux_prominence_percentile = flux_prominence_percentile

        self.window_samples = int(self.window_sec * self.sr)
        self.hop_samples = int(self.hop_sec * self.sr)

    # -------------------------------------------------------------------------
    # Method A: Baseline Fixed-Window Slicing
    # -------------------------------------------------------------------------
    def segment_fixed_window(self, y: np.ndarray) -> List[Dict[str, Any]]:
        """
        Slices audio uniformly into fixed 5.0-second windows with 2.5-second hop.
        """
        total_samples = len(y)
        if total_samples == 0:
            return []

        segments = []
        if total_samples <= self.window_samples:
            segments.append({
                "segment_index": 0,
                "start_sec": 0.0,
                "end_sec": round(total_samples / self.sr, 3),
                "waveform": y,
                "is_call_active": True,  # Blind assumption in fixed pipeline
                "method": "fixed_window"
            })
            return segments

        start = 0
        seg_idx = 0
        while start + self.window_samples <= total_samples:
            end = start + self.window_samples
            segments.append({
                "segment_index": seg_idx,
                "start_sec": round(start / self.sr, 3),
                "end_sec": round(end / self.sr, 3),
                "waveform": y[start:end],
                "is_call_active": True,
                "method": "fixed_window"
            })
            start += self.hop_samples
            seg_idx += 1

        return segments

    # -------------------------------------------------------------------------
    # Method B: Avian Bioacoustic Event Detection (AED)
    # -------------------------------------------------------------------------
    def _apply_bandpass(self, y: np.ndarray, lowcut: float, highcut: float) -> np.ndarray:
        """Applies 4th-order zero-phase Butterworth bandpass filter."""
        nyq = 0.5 * self.sr
        low = max(20.0, lowcut) / nyq
        high = min(nyq - 50.0, highcut) / nyq
        if low >= high:
            return y
        b, a = signal.butter(4, [low, high], btype="bandpass")
        return signal.filtfilt(b, a, y)

    def detect_events_bioacoustic(
        self,
        y: np.ndarray,
        bandpass_range: Optional[Tuple[float, float]] = None
    ) -> Tuple[List[Tuple[float, float]], np.ndarray, float]:
        """
        Detects call events using bandpass filtering and adaptive local noise-floor tracking.
        Returns:
            events: List of (start_sec, end_sec) for detected active calls
            envelope: short-term energy envelope
            noise_floor: estimated ambient background noise floor
        """
        if len(y) < int(0.1 * self.sr):
            return [], np.array([]), 0.0

        low, high = bandpass_range if bandpass_range else (self.bandpass_low, self.bandpass_high)
        y_filtered = self._apply_bandpass(y, low, high)

        # 50ms frames with 25ms hop
        frame_len = int(0.050 * self.sr)
        hop_len = int(0.025 * self.sr)

        # Compute frame RMS energy
        rms = librosa.feature.rms(y=y_filtered, frame_length=frame_len, hop_length=hop_len)[0]
        times = librosa.times_like(rms, sr=self.sr, hop_length=hop_len)

        if len(rms) == 0:
            return [], np.array([]), 0.0

        # Estimate background noise floor using 25th percentile of energy
        noise_floor = float(np.percentile(rms, 25))
        min_threshold = max(0.005, noise_floor * (10 ** (self.energy_snr_db / 20.0)))

        # Identify active frames
        active_mask = rms >= min_threshold

        # Group consecutive active frames into events
        raw_events = []
        in_event = False
        start_t = 0.0

        for t, active in zip(times, active_mask):
            if active and not in_event:
                in_event = True
                start_t = t
            elif not active and in_event:
                in_event = False
                dur = t - start_t
                if dur >= self.min_event_duration_sec:
                    raw_events.append((round(start_t, 3), round(t, 3)))

        if in_event:
            dur = times[-1] - start_t
            if dur >= self.min_event_duration_sec:
                raw_events.append((round(start_t, 3), round(times[-1], 3)))

        # Merge events closer than merge_tolerance_sec
        merged_events = []
        for ev in raw_events:
            if not merged_events:
                merged_events.append(ev)
            else:
                prev_start, prev_end = merged_events[-1]
                if ev[0] - prev_end <= self.merge_tolerance_sec:
                    merged_events[-1] = (prev_start, max(prev_end, ev[1]))
                else:
                    merged_events.append(ev)

        return merged_events, rms, noise_floor

    def segment_avian_aed(
        self,
        y: np.ndarray,
        bandpass_range: Optional[Tuple[float, float]] = None
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Segments audio using Avian Event Detection.
        Separates segments into:
            call_segments: 5-second windows centered around confirmed vocal events
            ambient_segments: 5-second windows extracted from quiet intervals
        """
        events, _, _ = self.detect_events_bioacoustic(y, bandpass_range)
        total_sec = len(y) / float(self.sr)

        call_segments = []
        for idx, (e_start, e_end) in enumerate(events):
            e_center = 0.5 * (e_start + e_end)
            w_start_sec = max(0.0, e_center - 0.5 * self.window_sec)
            w_end_sec = min(total_sec, w_start_sec + self.window_sec)
            if w_end_sec - w_start_sec < self.window_sec:
                w_start_sec = max(0.0, w_end_sec - self.window_sec)

            s_idx = int(w_start_sec * self.sr)
            e_idx = int(w_end_sec * self.sr)
            wave = y[s_idx:e_idx]

            if len(wave) >= int(self.window_sec * self.sr * 0.9):
                call_segments.append({
                    "segment_index": idx,
                    "start_sec": round(w_start_sec, 3),
                    "end_sec": round(w_end_sec, 3),
                    "event_start_sec": e_start,
                    "event_end_sec": e_end,
                    "waveform": wave,
                    "is_call_active": True,
                    "method": "avian_aed"
                })

        # Identify quiet intervals longer than window_sec with no call activity
        ambient_segments = []
        if len(events) == 0:
            # Entire recording is ambient
            fixed_amb = self.segment_fixed_window(y)
            for seg in fixed_amb:
                seg["is_call_active"] = False
                seg["method"] = "avian_aed_ambient"
                ambient_segments.append(seg)
        else:
            event_mask = np.zeros(int(total_sec * 10), dtype=bool)
            for e_s, e_e in events:
                event_mask[int(e_s * 10):int(e_e * 10)] = True

            # Find contiguous non-event blocks
            cur_quiet_start = None
            for i, active in enumerate(event_mask):
                t_sec = i / 10.0
                if not active and cur_quiet_start is None:
                    cur_quiet_start = t_sec
                elif active and cur_quiet_start is not None:
                    q_dur = t_sec - cur_quiet_start
                    if q_dur >= self.window_sec:
                        s_idx = int(cur_quiet_start * self.sr)
                        e_idx = s_idx + self.window_samples
                        if e_idx <= len(y):
                            ambient_segments.append({
                                "segment_index": len(ambient_segments),
                                "start_sec": round(cur_quiet_start, 3),
                                "end_sec": round(cur_quiet_start + self.window_sec, 3),
                                "waveform": y[s_idx:e_idx],
                                "is_call_active": False,
                                "method": "avian_aed_ambient"
                            })
                    cur_quiet_start = None

        return call_segments, ambient_segments

    # -------------------------------------------------------------------------
    # Method C: Adaptive Spectral-Flux & Prominence Segmentation
    # -------------------------------------------------------------------------
    def detect_events_spectral_flux(self, y: np.ndarray) -> List[Tuple[float, float]]:
        """
        Detects sudden vocalization onsets using positive half-wave rectified spectral flux.
        """
        if len(y) < int(0.2 * self.sr):
            return []

        # STFT
        n_fft = 1024
        hop_length = int(0.020 * self.sr)  # 20ms
        D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

        # Positive spectral flux (onset strength envelope)
        flux = librosa.onset.onset_strength(S=librosa.amplitude_to_db(D, ref=np.max), sr=self.sr, hop_length=hop_length)
        times = librosa.times_like(flux, sr=self.sr, hop_length=hop_length)

        if len(flux) == 0:
            return []

        # Threshold using configurable prominence percentile
        thresh = float(np.percentile(flux, self.flux_prominence_percentile))
        peaks, props = signal.find_peaks(flux, height=thresh, distance=int(0.2 / 0.02))

        events = []
        for p in peaks:
            peak_t = times[p]
            ev_start = max(0.0, peak_t - 0.1)
            ev_end = min(len(y)/self.sr, peak_t + 0.4)
            events.append((round(ev_start, 3), round(ev_end, 3)))

        # Merge closely spaced peaks
        merged = []
        for ev in events:
            if not merged:
                merged.append(ev)
            else:
                prev_s, prev_e = merged[-1]
                if ev[0] - prev_e <= self.merge_tolerance_sec:
                    merged[-1] = (prev_s, max(prev_e, ev[1]))
                else:
                    merged.append(ev)

        return merged

    def segment_spectral_flux(self, y: np.ndarray) -> List[Dict[str, Any]]:
        """Extracts 5-second windows centered on spectral-flux onsets."""
        events = self.detect_events_spectral_flux(y)
        total_sec = len(y) / float(self.sr)

        segments = []
        for idx, (e_s, e_e) in enumerate(events):
            center = 0.5 * (e_s + e_e)
            w_start = max(0.0, center - 0.5 * self.window_sec)
            w_end = min(total_sec, w_start + self.window_sec)
            if w_end - w_start < self.window_sec:
                w_start = max(0.0, w_end - self.window_sec)

            s_idx = int(w_start * self.sr)
            e_idx = int(w_end * self.sr)
            segments.append({
                "segment_index": idx,
                "start_sec": round(w_start, 3),
                "end_sec": round(w_end, 3),
                "event_start_sec": e_s,
                "event_end_sec": e_e,
                "waveform": y[s_idx:e_idx],
                "is_call_active": True,
                "method": "spectral_flux"
            })
        return segments
