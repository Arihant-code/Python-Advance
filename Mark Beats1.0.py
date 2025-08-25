import sys, os, time, threading
import numpy as np, librosa, sounddevice as sd
from pydub import AudioSegment

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QWidget,
    QPushButton, QFileDialog, QLabel, QSlider, QMessageBox, QFrame,
    QProgressBar, QComboBox, QDialog
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import (
    QFont, QPalette, QBrush, QColor, QLinearGradient, QGuiApplication
)

class AudioPlayer(QObject):
    position_changed = pyqtSignal(float)
    playback_finished = pyqtSignal()
    def __init__(self):
        super().__init__()
        self.data = None
        self.sr = None
        self.stream = None
        self.play_pos = 0
        self.is_playing = False
        self.start_time = 0
        self.pause_time = 0
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_position)
        self.total = 0
    def load(self, path):
        self.data, self.sr = librosa.load(path, sr=None, mono=True)
        self.total = len(self.data) / self.sr
        self.play_pos = 0
        return True
    def _audio_callback(self, out, frames, _, status):
        start, end = self.play_pos, self.play_pos + frames
        chunk = self.data[start:end]
        if len(chunk) < frames:
            out[:len(chunk), 0] = chunk
            out[len(chunk):, 0] = 0
            self.stop()
            self.playback_finished.emit()
        else:
            out[:, 0] = chunk
            self.play_pos = end
    def play(self):
        if self.is_playing:
            self.stop()
        self.is_playing = True
        self.stream = sd.OutputStream(samplerate=self.sr, channels=1,
                                      callback=self._audio_callback, blocksize=1024)
        self.play_pos = int(self.pause_time * self.sr)
        self.stream.start()
        self.start_time = time.time() - self.pause_time
        self.timer.start(30)
    def pause(self):
        if self.is_playing:
            self.pause_time = time.time() - self.start_time
            self.stream.stop()
            self.is_playing = False
            self.timer.stop()
    def resume(self):
        if not self.is_playing:
            self.play()
    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
        self.is_playing = False
        self.play_pos = 0
        self.pause_time = 0
        self.timer.stop()
    def seek(self, pos):
        self.pause_time = pos
        self.play_pos = int(pos * self.sr)
        if self.is_playing:
            self.play()
    def _update_position(self):
        pos = time.time() - self.start_time
        if pos >= self.total:
            pos = self.total
            self.stop()
            self.playback_finished.emit()
        self.position_changed.emit(pos)

class WaveformCanvas(FigureCanvas):
    def __init__(self, parent=None):
        fig = Figure(facecolor='#222')
        super().__init__(fig)
        self.ax = fig.add_subplot(111, facecolor='#111')
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.wave_line = None
        self.playhead = None
        self.beat_lines = []
        self.timestamps = []
        self.threshold = 0.3
        self.show_overlay = False
        self._data = None
        self._sr = None
    def _draw_overlay(self):
        duration = len(self._data) / self._sr
        thr = self.threshold
        self.ax.axhline(thr, color='#daa520', lw=1, alpha=0.7)
        self.ax.axhline(-thr, color='#daa520', lw=1, alpha=0.7)
        self.ax.fill_between(
            [0, duration],
            [-thr, -thr],
            [thr, thr],
            color='#ffd700',
            alpha=0.2
        )
    def load_waveform(self, data, sr):
        self._data, self._sr = data, sr
        self.ax.clear()
        duration = len(data) / sr
        self.ax.set_xlim(0, duration)
        self.ax.set_ylim(-1.1, 1.1)
        factor = max(1, len(data) // 3000)
        d = data[::factor]
        t = np.linspace(0, duration, len(d))
        self.ax.fill_between(t, d, color='#ffd700', alpha=0.2)
        self.wave_line, = self.ax.plot(t, d, color='#daa520', lw=1)
        self.playhead = self.ax.axvline(0, color='#ff6b6b', lw=2)
        if self.show_overlay:
            self._draw_overlay()
        self.draw()
    def detect_beats(self, sens, progress_callback):
        _, beats = librosa.beat.beat_track(y=self._data, sr=self._sr, units='time')
        total = len(beats)
        for ln in self.beat_lines:
            ln.remove()
        for txt in self.timestamps:
            txt.remove()
        self.beat_lines.clear()
        self.timestamps.clear()
        for i, b in enumerate(beats):
            progress_callback(int((i + 1) / total * 100))
            idx = int(b * self._sr)
            if idx < len(self._data):
                w0, w1 = max(0, idx - 512), min(len(self._data), idx + 512)
                if np.max(np.abs(self._data[w0:w1])) >= sens:
                    ln = self.ax.axvline(b, color='#ff69b4', ls='--', lw=1, alpha=0.7)
                    ts = time.strftime('%M:%S', time.gmtime(b))
                    txt = self.ax.text(b, 1.05, ts, color='#fff', fontsize=8, ha='center')
                    self.beat_lines.append(ln)
                    self.timestamps.append(txt)
        if self.show_overlay:
            self._draw_overlay()
        self.draw()
    def update_playhead(self, pos):
        self.playhead.set_xdata([pos, pos])
        self.draw_idle()

class MarkBeatsApp(QMainWindow):
    def __init__(self):
        super().__init__()
        dlg = QDialog(self, flags=Qt.WindowType.FramelessWindowHint)
        dlg.setStyleSheet("background:#444; color:#fff; border-radius:8px;")
        lbl = QLabel("Enabling Mark Beats 1.0", alignment=Qt.AlignmentFlag.AlignCenter)
        lbl.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        lay = QVBoxLayout(dlg)
        lay.addWidget(lbl)
        dlg.resize(300, 100)
        dlg.show()
        QTimer.singleShot(2500, dlg.accept)
        self.setWindowTitle("Mark Beats 1.0")
        self.setGeometry(100, 100, 900, 600)
        self.player = AudioPlayer()
        self.player.position_changed.connect(self._on_pos)
        self.player.playback_finished.connect(self._on_done)
        self._build_ui()
        self.center()
    def center(self):
        qr = self.frameGeometry()
        cp = QGuiApplication.primaryScreen().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())
    def _build_ui(self):
        pal = self.palette()
        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, QColor('#fff8dc'))
        grad.setColorAt(1.0, QColor('#daa520'))
        pal.setBrush(QPalette.ColorRole.Window, QBrush(grad))
        self.setPalette(pal)
        cw = QFrame()
        self.setCentralWidget(cw)
        v = QVBoxLayout(cw)
        v.setSpacing(10)
        v.setContentsMargins(20, 20, 20, 20)
        h = QHBoxLayout()
        self.load_btn = QPushButton("Load MP3")
        self.load_btn.clicked.connect(self._on_load)
        h.addWidget(self.load_btn)
        self.file_lbl = QLabel("No file loaded")
        h.addWidget(self.file_lbl)
        h.addStretch()
        v.addLayout(h)
        self.canvas = WaveformCanvas()
        v.addWidget(self.canvas, 1)
        ctrl = QFrame()
        ctrl.setStyleSheet("background:rgba(0,0,0,0.4);border-radius:8px;")
        hl = QHBoxLayout(ctrl)
        hl.addWidget(QLabel("Sensitivity:"))
        self.sld = QSlider(Qt.Orientation.Horizontal)
        self.sld.setRange(1, 100)
        self.sld.setValue(30)
        self.sld.valueChanged.connect(self._on_sens)
        hl.addWidget(self.sld)
        self.sens_lbl = QLabel("0.30")
        hl.addWidget(self.sens_lbl)
        hl.addWidget(QLabel("Preset:"))
        self.presets = QComboBox()
        for name, thr in [("Default", 0.3), ("Pop", 0.2), ("Rock", 0.4), ("HipHop", 0.5), ("EDM", 0.35)]:
            self.presets.addItem(name, thr)
        self.presets.currentIndexChanged.connect(self._on_preset)
        hl.addWidget(self.presets)
        self.ov_btn = QPushButton("Overlay")
        self.ov_btn.clicked.connect(self._toggle_overlay)
        hl.addWidget(self.ov_btn)
        self.detect_btn = QPushButton("Detect Beats")
        self.detect_btn.clicked.connect(self._on_detect)
        self.detect_btn.setEnabled(False)
        hl.addWidget(self.detect_btn)
        self.detect_bar = QProgressBar()
        self.detect_bar.setVisible(False)
        hl.addWidget(self.detect_bar)
        v.addWidget(ctrl)
        ph = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self._on_play)
        self.play_btn.setEnabled(False)
        ph.addWidget(self.play_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._on_stop)
        self.stop_btn.setEnabled(False)
        ph.addWidget(self.stop_btn)
        ph.addStretch()
        self.time_lbl = QLabel("00:00/00:00")
        ph.addWidget(self.time_lbl)
        v.addLayout(ph)
        tl = QHBoxLayout()
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 1000)
        self.timeline.sliderPressed.connect(lambda: setattr(self, 'seeking', True))
        self.timeline.sliderReleased.connect(self._finish_seek)
        self.timeline.valueChanged.connect(self._move_seek)
        tl.addWidget(self.timeline)
        v.addLayout(tl)
        self.seeking = False
    def _on_load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select MP3", "", "MP3 Files (*.mp3)")
        if not p:
            return
        if not p.lower().endswith('.mp3'):
            QMessageBox.warning(self, "Invalid", "Select MP3 only")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Mark Beats 1.0 - Importing MP3")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Loading audio into Mark Beats 1.0..."))
        pb = QProgressBar()
        pb.setRange(0, 0)
        lay.addWidget(pb)
        dlg.resize(300, 80)
        dlg.show()
        QApplication.processEvents()
        success = self.player.load(p)
        dlg.accept()
        if not success:
            QMessageBox.critical(self, "Error", "Failed to load MP3 file.")
            return
        self.file_lbl.setText(os.path.basename(p))
        self.canvas.load_waveform(self.player.data, self.player.sr)
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.detect_btn.setEnabled(True)
        self.timeline.setMaximum(int(self.player.total * 1000))
        self._update_time(0, self.player.total)
    def _on_play(self):
        if self.player.is_playing:
            self.player.pause()
            self.play_btn.setText("Resume")
        else:
            self.player.play()
            self.play_btn.setText("Pause")
    def _on_stop(self):
        self.player.stop()
        self.play_btn.setText("Play")
        self.timeline.setValue(0)
        self.canvas.update_playhead(0)
    def _on_sens(self, v):
        val = v / 100
        self.sens_lbl.setText(f"{val:.2f}")
        self.canvas.threshold = val
    def _on_preset(self, i):
        thr = self.presets.currentData()
        self.sld.setValue(int(thr * 100))
    def _toggle_overlay(self):
        self.canvas.show_overlay = not self.canvas.show_overlay
        self.ov_btn.setText("Hide" if self.canvas.show_overlay else "Overlay")
        self.canvas.load_waveform(self.canvas._data, self.canvas._sr)
    def _on_detect(self):
        self.detect_bar.setVisible(True)
        self.detect_bar.setValue(0)
        self.detect_bar.setRange(0, 100)
        threading.Thread(target=lambda: self.canvas.detect_beats(
            self.canvas.threshold, lambda v: self.detect_bar.setValue(v)
        )).start()
    def _on_pos(self, pos):
        if not self.seeking:
            self.timeline.setValue(int(pos * 1000))
            self.canvas.update_playhead(pos)
            self._update_time(pos, self.player.total)
    def _move_seek(self, v):
        if self.seeking:
            p = v / 1000
            self.canvas.update_playhead(p)
            self._update_time(p, self.player.total)
    def _finish_seek(self):
        self.seeking = False
        self.player.seek(self.timeline.value() / 1000)
    def _on_done(self):
        self.play_btn.setText("Play")
        self.timeline.setValue(0)
        self.canvas.update_playhead(0)
    def _update_time(self, cur, tot):
        m, s = divmod(int(cur), 60)
        M, S = divmod(int(tot), 60)
        self.time_lbl.setText(f"{m:02d}:{s:02d}/{M:02d}:{S:02d}")

def main():
    app = QApplication(sys.argv)
    w = MarkBeatsApp()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
